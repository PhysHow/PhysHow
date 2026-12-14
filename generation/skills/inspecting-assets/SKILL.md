---
name: inspecting-assets
description: "Use after building an asset, when reading the output of python -m generation.inspect and comparing the asset with its reference sheet or the request. Covers what each printed number means and when it shows a problem (box, mass, V1, joint direction and sweep contacts, joint pairs); the panel order of sheet.png and compare.png and the asset's −y front; joints.png; what a render can settle (the kind of object, which parts exist, their arrangement and rough proportions, colour and material, gross interpenetration or floating) and what only the numbers settle (absolute size, mass, travel, clearance); and how far to trust a generated reference sheet."
---

# Inspecting assets

`python -m generation.inspect <asset dir> [--reference <png>] [--out <dir>]` loads one built asset on its own, every joint at 0, prints its numbers and writes its pictures into `--out` (default `/tmp/inspect/<model>/`).

## The numbers

| Printed | Clean when |
|---|---|
| box at rest: low, high, size of the visuals, m | each size equals the overall constant in `program.py` within 1 mm. `low` z is the asset's bottom below its origin: in `scene.json` its z is the support's top minus `low` z, in the support's frame when the object is `on` it |
| mass: each part and the total, kg | the total is within 20% of the real product's mass, and under 2.27 kg for what the robot lifts |
| V1: visible→collision and collision→visible, mm | `ok`, both at most 1 mm; the lines under it name the worst points |
| per joint: range and the direction positive travel moves the part's centre of mass, with the side (front −y, right +x, up +z) | the range is the travel you wrote; the direction is the way the part opens |
| per joint: 9 values over its range, each with its penetrating pairs and depth | no pair prints; a pair prints only when it overlaps by more than V2's 1 mm tolerance, so flush contact does not print |
| per pair of joints: the poses of a 5 × 5 grid with contact | none, or only poses the object never reaches in use, such as a door opened through its closed latch |

A joint that does not hold at rest shows in V2 in S3: "Rest" in parts-and-joints and "Reading V2" in its `references/sweep.md`.

`references/findings.md` maps each printed finding, and each kind of `compare.png` mismatch, to its edit in `program.py`.

## The pictures

- `sheet.png`: a 2 × 2 sheet rendered with Cycles on white, in the concept sheets' order: top-left front-right three-quarter view from 25° above, top-right front, bottom-left right side, bottom-right back. The side views are level and all four share one long-lens scale. The front is the asset's −y side and its right is +x: a part drawn on the wrong side shows in the wrong panel.
- `compare.png`, with `--reference`: the reference sheet on the left, `sheet.png` on the right, scaled to the same height. Compare panel with panel; each image has its own scale, so compare proportions, not sizes.
- `joints.png`: each joint at both ends of its range from the three-quarter view. The part moves the way the object's part moves, and nothing passes through anything at either end.

## What a picture settles

- what the object is;
- which parts exist, and which are missing or extra;
- their arrangement and rough proportions;
- colour and material;
- gross interpenetration or floating: a part hanging in air, a door sunk into its body.

## What only the numbers settle

Absolute size, mass, travel and clearance. A part 2 cm too long or a 2 mm overlap looks the same in a render; when a picture and a number disagree, the number is right.

Pictures are unreliable for fine judgement and often miss small geometric errors that direct measurements catch. Use them for the coarse questions above and do not iterate on small visual differences.

## The reference is generated

- A concept sheet is a generated picture: not to scale, its views may disagree with each other, and a part may be drawn wrong or be missing.
- When it disagrees with `request.md` or a photo in `images/`, those win.
- Without a reference, compare against the request text: every part it names is there, arranged and moving the way it describes.
- A difference is worth fixing when a part the task handles is missing or misplaced, the object reads as another kind, or a colour the task relies on is wrong. A curve, a bevel or a proportion that only the sheet suggests is not.

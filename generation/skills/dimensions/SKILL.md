---
name: dimensions
description: Use before writing an asset program and again after building it. Covers deciding the real dimensions of an object and of each functional part (overall size, the size and travel of every part that moves or is handled, wall thickness, the width of the part the robot grasps and the weight of what it lifts) from the request's pictures, product specifications and common knowledge; standard heights of furniture and rooms; measuring the built asset with fa.bounds, model.json and the compiled MuJoCo model; and checking that dimensions and densities give the real mass.
license: Apache-2.0
metadata:
  source: "adapted from 3DCodeVerse (Apache-2.0)"
---

# Dimensions

Every number in an asset program is a claim about the real object. Write the numbers down before you model, build from them, then measure the build and compare.

## Write the numbers first

Before the first shape, put the object's dimensions at the top of `program.py` as named constants in metres, one per line, each with a comment naming its source: the request text, a picture, a product specification, or common knowledge.

| What | Write down |
|---|---|
| Overall | width, depth, height of the object in the pose it rests in |
| Each functional part | its size and its position on the body: lid, door, drawer, button, knob, handle, cap, bay, slot |
| Each moving part | its travel stop to stop: a hinge's range in radians, a slide's in metres, from the real product |
| Walls | thickness of every shell, panel and board, and the base thickness of vessels |
| Grasped part | its width across the jaw where the robot grasps it |
| Mass | the real product's mass, for anything the robot lifts or moves |

Derive every other number from these constants: a lid's width is the body's width minus two walls, not a second typed value. A number typed twice drifts apart from itself.

## Where the numbers come from

- A product specification (a manual, a retailer listing, a standard size such as AA cell, A4 sheet, 750 ml bottle) is the first source. Use the stated value.
- The request's pictures give proportions. Take one dimension you know (from a specification, or a standard item in the picture such as a hand, a coin, an outlet plate, a standard battery) and scale every other one by its pixel ratio in a straight-on view. Ratios read off a view at an angle are foreshortened along the depth axis.
- Common knowledge fills what neither gives: the size of the same kind of product as sold. Pick a value inside the range real products span; do not take an end of the range.
- Parts keep the real proportions to the body: a 3 cm button on a 6 cm remote reads as a toy.

## Robot-related dimensions

- The jaw opens to 0.08 m. An object the robot picks up has a part under 8 cm across the jaw where it is grasped (a handle, a rim, a neck, the narrow side of a box).
- The hand lifts at most 2.27 kg. That limit counts the object's whole mass, liquid and contents included.
- Model the real object at its real size and mass. Do not shrink a part or lighten an object to suit the hand; requests are chosen so that a real part fits and a real weight is liftable.
- The arm's base stands 0.39 m above the floor plus a lift of 0 to 1.0 m. Furniture keeps its real height; the lift covers the range of real work surfaces.

## Furniture and rooms

Furniture and rooms take standard sizes unless the request shows otherwise. Heights are to the top surface, from the floor.

| Item | Height, m | Other |
|---|---|---|
| Kitchen counter | 0.90 to 0.92 | depth 0.60 to 0.65, worktop 0.03 to 0.04 thick |
| Bathroom vanity | 0.80 to 0.90 | depth 0.45 to 0.55 |
| Dining table, desk | 0.72 to 0.76 | top 0.02 to 0.04 thick |
| Coffee table | 0.40 to 0.46 | |
| Bar counter | 1.02 to 1.07 | |
| Chair seat | 0.43 to 0.48 | |
| Bed (mattress top) | 0.50 to 0.65 | |
| Nightstand | 0.55 to 0.70 | |
| Wall cabinet underside | 1.35 to 1.45 | 0.45 to 0.50 above the counter, depth 0.30 to 0.35 |
| Shelf spacing in a bookcase | 0.25 to 0.40 apart | boards 0.018 to 0.025 thick |
| Interior door | 2.00 to 2.10 | 0.75 to 0.90 wide |
| Window sill | 0.80 to 1.00 | |
| Ceiling | 2.40 to 2.70 | |
| Interior wall | | 0.10 to 0.15 thick |

A room's walls stand at least about 2.5 m from where the robot works, so the wide camera, which stays inside the walls, has room to frame the scene.

## Wall thickness

Take the thickness the real product has. Typical values by construction:

| Construction | Thickness |
|---|---|
| Injection-moulded plastic housing | 1.5 to 3 mm |
| Glass bottle, jar, drinking glass | 2 to 4 mm wall, 4 to 8 mm base |
| Ceramic mug, bowl | 3 to 6 mm |
| Sheet-metal panel, can | 0.2 mm (can) to 1.5 mm (appliance panel) |
| Wooden board, cabinet panel | 15 to 19 mm |
| Cardboard box | 3 to 5 mm (corrugated), 0.5 to 1 mm (folding carton) |

## Mass

The exporter assigns each link one density, the average of its material densities weighted by visual volume. MuJoCo multiplies that density by the sum of the collision piece volumes. Overlapping collision pieces count the shared volume twice. For a link without collision pieces, the exporter writes the sum of the visual masses to `inertial.mass`.

- For a hollow product, model the walls at their real thickness in both the visuals and the collision pieces. Start with the real material density.
- For a single-material link with simplified collision geometry, divide the target mass by the sum of the collision piece volumes to get the effective density.
- Include contents such as liquid in a full bottle in the target mass. Check the compiled body masses below.

## Measure the build

- `fa.bounds(name)` returns `(low, high)` of a visual, or of all a part's visuals, in that part's frame. For the root part the frame is the asset's. Check a size inside the program with `assert abs((high - low)[2] - HEIGHT) < 1e-3, (low, high)`: `python -m generation.build` prints Blender's output only when the program fails, and a failed assert shows the measured values.
- `fa.bounds` and the export read the evaluated mesh: modifiers applied, transform baked in.
- A subdivision surface on a cube cage, applied, has 84% of the cage's extent at every level in Blender 5.2; budget for the shrink or size the cage up.
- A bevel modifier keeps a box's extents. A solidify modifier with its default offset adds its thickness on the side opposite the face normals.
- `obj.dimensions` and `obj.bound_box` are in the object's own axes; on a rotated object they differ from the world-space extent. Take world vertices (`obj.matrix_world` times each vertex) for a rotated object.
- The round shapes of `generation.author` are inscribed polygons whose chord sag is under 1 mm; their extents come out short by at most that.
- `fa.box`, `fa.box_shell` take full extents; `fa.collide` primitives take MuJoCo half sizes; `fa.cylinder` takes a radius and a full length, centred on `at`; a `revolve_shell` profile is in radius, not diameter, and starts at z = 0.

After building, measure the compiled model: every body's mass and the collision box of the whole asset at its drawn pose.

```python
import sys, mujoco, numpy as np
from physhow.sim.objects import Object
spec = mujoco.MjSpec()
Object("a", sys.argv[1], fixed=True).build(spec, [0, 0, 0], [1, 0, 0, 0])
model = spec.compile(); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
for b in range(1, model.nbody):
    print(model.body(b).name, f"{model.body_mass[b]:.4f} kg")
geoms = [g for g in range(model.ngeom) if model.geom_group[g] == 0]
corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
pts = np.concatenate([data.geom_xpos[g] + (model.geom_aabb[g, :3] + corners * model.geom_aabb[g, 3:]) @ data.geom_xmat[g].reshape(3, 3).T for g in geoms])
print("collision box", pts.min(0).round(4), pts.max(0).round(4))
```

Run it as `python /tmp/measure.py {asset dir}`. `model.json` holds each link's `pos` in the asset's frame and its `density`, and each joint's `range`.

## Compare

- Each overall extent equals its written constant within 1 mm. A larger difference is a convention error: radius for diameter, full for half extent, a centre taken for a base, a part measured in its own frame, a subdivision shrinking the cage.
- Each moving part's `range` in `model.json` is the travel you wrote down.
- The grasped part's width across the jaw is under 0.08 m in the built mesh, not only in the constants.
- The sum of body masses of an object the robot lifts is under 2.27 kg and within 20% of the real product's mass. If it falls outside that range, check collision volumes, overlaps, wall thickness and material densities.
- In `scene.json`, an object's `z` is the top of its support minus the object's low `z` from the collision box, so it rests without a gap or a penetration; for an object `on` its support, the top is in the support's frame.

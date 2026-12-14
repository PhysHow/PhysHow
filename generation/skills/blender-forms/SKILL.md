---
name: blender-forms
description: "Use when writing an asset program.py and a part is more than a plain box, cylinder or sphere: turning a described shape into a modelling technique (generation.author shapes first; native bpy spin/screw lathes, curve bevel sweeps, solidify shells, boolean holes and slots, bevelled edges, array/mirror, taper and twist, subsurf with creases), repeated, mirrored and ring-arrayed copies, the convex collision pieces that match each technique within V1's 1 mm, and the bpy traps of headless Blender 5.2 that break the exported meshes (modifier_apply and join context, primitive_cube_add size, transform_apply, subsurf shrink)."
license: Apache-2.0
metadata: {source: "adapted from 3DCodeVerse (Apache-2.0)"}
---

# Blender forms

You have a described shape for one part of an asset. You produce visual meshes and convex collision pieces for it in `program.py`, so that the part looks like the description and passes V1.

## What is judged

- V1 (`python -m generation.asset_check <asset dir>`): per part, every point of the visible visual surface lies within 1 mm of a collision piece, and every point of a collision piece's surface lies within 1 mm of a visual. A `hull` or `mesh` piece counts as its convex hull. A collision point inside any visual of the same part counts as 0; visual surface inside another visual of the same part is not sampled.
- Every collision piece is convex. A concave visual (shell, hole, slot, L, twist) collides as several convex pieces, each covering a convex region of the solid; one piece over a concave region covers air and fails V1.
- Visual volumes weight the part's average material density. MuJoCo applies that density to each collision piece, counting any overlap twice. See the dimensions skill for the mass check.
- The exported OBJ (physics, V1), `model.blend` (the Cycles render) and a `mesh` collision piece all take the object as evaluated: modifiers applied, object transform (mirroring included) baked into the vertices. Objects never passed to `fa.visual` are not exported.

## Form to technique

Take the `generation.author` shape when one fits: it makes the visual and its collision pieces from the same numbers and passes V1 by construction. The native rows are for forms no shape covers; their collision column says which pieces match.

| Form | Technique | Collision pieces |
|---|---|---|
| block, plate, rod, ball, rod with round ends | `fa.box`, `fa.cylinder`, `fa.sphere`, `fa.capsule` | built in |
| stepped or L-shaped slab, frame, open box | `fa.panels` (non-overlapping boxes), `fa.box_shell` | built in |
| wedge, tapered block, any convex solid | `fa.block`; or SIMPLE_DEFORM `TAPER` on a box | `hull` of the evaluated vertices (0.000 mm measured) |
| turned solid: knob, leg, bottle, hub | `fa.revolve_solid`; native: `bmesh.ops.spin`, or SCREW with `screw_offset = 0` | built in; native: hulls per convex stretch of the profile |
| vessel open at the top: cup, pot, bowl | `fa.revolve_shell` | built in |
| round bar along a path: handle, rail, hoop, coil spring | `fa.sweep`; a helix `path` makes a spring | built in |
| non-round profile along a path: moulding, rim, gasket | curve with `bevel_mode = 'OBJECT'`, `bevel_object` = closed 2-D profile curve, `use_fill_caps = True` | one `hull` per straight run of the path (convex profile); split a concave profile into convex pieces first |
| thread, knurl, ribs up to 2 mm deep | SCREW on a closed profile: `screw_offset` = pitch, `iterations` = turns, on a core cylinder | one cylinder at mid-depth radius: off by half the depth both ways (0.70 mm measured on a 1.4 mm thread) |
| wall of constant thickness: tray, housing, hood | SOLIDIFY, `offset = -1` (grows inward from outward normals), `use_even_offset = True` | one piece per wall (boxes for flat walls); one hull over the whole shell fills the cavity (45.9 mm measured on a 5 cm deep tray) |
| hole, slot, pocket, notch | BOOLEAN `DIFFERENCE`, solver `EXACT` or `MANIFOLD`, cutter through the face | pieces around the opening: for a round hole one `hull` per hole-polygon edge, spanning out to the outline (0.000 mm measured); boxes around a slot |
| softened edges | BEVEL modifier with `width` and `segments` set | width up to 1.3 mm: keep the box piece (the box corner stands 0.73 x width outside the round); wider: `hull` of the bevelled vertices (0.15 mm measured at 3 mm) |
| smooth organic body with some sharp seams | SUBSURF on a coarse cage, `crease_edge` edge attribute 1.0 on the seams | convex: `hull` of the evaluated vertices (0.31 mm measured, level 2); otherwise hulls per convex slice |
| twist, bend | SIMPLE_DEFORM `TWIST` / `BEND` on a mesh with rings along its length (`bmesh.ops.subdivide_edges`) | one `hull` per ring-to-ring slice (0.000 mm measured) |
| N equal features, a ring of N, a left/right pair | a loop of shape calls; see Repeats | each copy's own pieces |

Relief up to about 0.5 mm on a face (icons, labels, embossing) is visual only, with no collision piece of its own (simulation-pitfalls, "Load-bearing parts are heavy enough, and touch with one piece per face"). The face's piece stays within V1's 1 mm of the relief.

`references/forms.md` has two worked recipes with their collision pieces: a box-section beam between two points, and a round hole or pocket cut with BOOLEAN.

## Getting a native mesh into the asset

Build the source object with `bmesh` or a curve, add its modifiers, then turn it into a plain closed mesh without operators:

```python
dg = bpy.context.evaluated_depsgraph_get()
mesh = bpy.data.meshes.new_from_object(source.evaluated_get(dg))   # modifiers applied, curves converted
bm = bmesh.new(); bm.from_mesh(mesh)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)            # weld seams and caps
bmesh.ops.holes_fill(bm, edges=bm.edges)                           # close open ends
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)                  # wind outward
bm.to_mesh(mesh); bm.free()
obj = bpy.data.objects.new("rim", mesh); bpy.context.scene.collection.objects.link(obj)
fa.visual(part, obj, wood)
fa.collide(part, "rim", "hull", points=[v.co[:] for v in mesh.vertices])
```

- The vertices are in the part frame: place them there, or give the object a location, rotation and scale.
- `fa.visual` needs a closed mesh: before it, every `BMEdge.is_manifold` is true and `bm.calc_volume(signed=True) > 0`.
- A `hull` taken from visual vertices is exact only where that region of the visual is convex; take the vertices of one convex region per piece.

## bpy traps in headless Blender 5.2

| Trap | What happens | Do instead |
|---|---|---|
| `bpy.ops.object.modifier_apply` | `poll() failed, context is incorrect` unless the object is active and selected | `new_from_object`; or the call inside `bpy.context.temp_override(object=o, active_object=o, selected_objects=[o])` |
| `bpy.ops.object.convert` | `CANCELLED`, "No editable objects to convert" | `new_from_object` |
| `bpy.ops.object.join` | `poll()` fails without an active object; with one, the result is the active object with its name and transform | keep separate non-overlapping visuals in the part, or build one `bmesh` |
| `primitive_cube_add(scale=s)` | extents are 2 x `s` (the default `size` is 2; the scale is baked into the mesh) | `size=1`; or `bmesh.ops.create_cube(bm, size=1)` then `bmesh.ops.scale` |
| `transform_apply(scale=True)` | `location` and `rotation` default to True and are baked too (a cube at x = 1 moved its vertices to x = 1 and its origin to 0) | pass all three keywords |
| duplicate object names | Blender names the second `leg.001`; export accepts only `[A-Za-z][A-Za-z0-9_]*` | name copies `leg_0`, `leg_1`, ... |
| an object made by an operator or a curve | it carries no material of the asset's, and `fa.visual` asserts | `fa.visual(part, obj, material)`; a second colour is a second visual |
| SUBSURF | vertices go to the limit surface: a cube cage shrinks to 0.8395 of its extents at every level, volume 0.31 at level 2 | draw the cage larger, or crease (`crease_edge` 1.0 kept the cube at full extents); read `fa.bounds(name)` |
| `bmesh.ops.spin` with only verts in `geom` | no faces | `geom = verts + edges`; then `remove_doubles` and `recalc_face_normals` (the profile came out wound inward) |
| SCREW | `use_merge_vertices` defaults to False: the axis seam stays open; a closed profile leaves both ends open | `use_merge_vertices = True`; `holes_fill` on the ends |
| curve `bevel_depth = 0` | a path with no faces | `bevel_depth > 0`, `use_fill_caps = True`, then weld: the caps come unwelded |
| BOOLEAN solver | `FLOAT`, `EXACT`, `MANIFOLD` (no `FAST`); a cutter coplanar with the face left 52 open edges with `FLOAT`, none with `EXACT` or `MANIFOLD` | `EXACT` or `MANIFOLD` |
| BEVEL defaults | `width` 0.1 m, clamped by `use_clamp_overlap` to what fits | set `width` in metres |
| SIMPLE_DEFORM defaults | `deform_axis` X, method `TWIST`; a 90 degree twist of a box with no inner rings lost 67% of its volume | set the axis; subdivide along the length |
| MIRROR | mirrors across the object's origin, not the world origin | put the origin on the symmetry plane |
| `bm.verts[i]` | `IndexError: outdated internal index table` | `bm.verts.ensure_lookup_table()` first |

## Repeats, mirrors and rings

- Build one function for the feature and call it once per copy with its own `at`, `quat` and name `f"{name}_{k}"`: every copy gets its visual and its collision pieces from the same numbers.
- Derive positions from the count: a ring of N at angle `2 * pi * k / N`, turned by `quat = (cos(a / 2), 0, 0, sin(a / 2))` about z. A typed list of angles drifts when N changes.
- A pair mirrored about x = 0 is the same call with `x` negated; a native mirrored copy is the object under scale x = -1.
- An ARRAY modifier (`use_object_offset` with an empty rotated `2 * pi / N` for a ring) or a MIRROR modifier yields one visual; place its collision pieces with the same loop of transforms.
- Copies with their own joint (left and right doors, wheels) are separate parts, each with its own `fa.Hinge` or `fa.Slide` and anchor.
- Keep copies clear of one another and the body they sit on. Overlapping collision pieces add mass twice in the shared region. Copies that differ in the description (a large and a small loop) are separate calls with their own dimensions.

## Checking your work

- `python -m generation.build <asset dir>` runs the program; `python -m generation.asset_check <asset dir>` prints, per part, the worst point each way and the piece it belongs to.
- A large collision-to-visual distance means a piece covers air: split it at the concave region. A large visible-to-collision distance means visual surface with no piece near it: add a piece or grow one.
- Print `fa.bounds(name)` after SUBSURF, BEVEL and SOLIDIFY and compare it with the described extents.
- `python -m generation.render <env> --stills` renders the scene from each asset's `model.blend` with Cycles.

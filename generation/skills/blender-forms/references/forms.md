# Two forms with no single shape call

Each recipe is a function to paste into `program.py`, which imports `bmesh`, `bpy`, `numpy as np` and `generation.author as fa`. It draws the visual and its collision pieces from the same numbers, so it passes V1.

## A box-section beam between two points

`fa.sweep(part, name, [start, end], radius, material)` and `fa.capsule` already make a round bar between two points. For a rectangular strut, brace, rail or slat set at an angle, compute its eight corners from the end points and give them to `fa.block`. The length comes from the points and no Euler angles are involved. The hull is its own collision piece.

```python
def beam(part, name, start, end, width, height, material, up=(0.0, 0.0, 1.0)):
    """A box-section beam, its end faces centred on `start` and `end`; `height` lies along `up`
    turned square to the beam, `width` across it."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    along = (end - start) / np.linalg.norm(end - start)
    tall = np.asarray(up, float) - np.dot(up, along) * along
    assert np.linalg.norm(tall) > 1e-6, f"{name}: up runs along the beam"
    tall /= np.linalg.norm(tall)
    wide = np.cross(along, tall)
    corners = [p + i * width / 2 * wide + j * height / 2 * tall
               for p in (start, end) for i in (-1, 1) for j in (-1, 1)]
    return fa.block(part, name, corners, material)
```

- `up` sets the roll. A vertical beam needs an `up` that is not vertical, such as `(0, -1, 0)`.
- End one beam on the other's face so their collision pieces do not count the shared volume twice.

## A round hole or pocket in a plate

A BOOLEAN `DIFFERENCE` cuts the visual. Around the opening, the collision pieces are one hull per side of an n-gon inscribed in the hole, each reaching out to the plate's outline. A pocket also gets one box under its floor.

```python
def plate_with_hole(part, name, size, radius, depth, material, at=(0.0, 0.0, 0.0)):
    """A plate of full extents `size` centred `at`, with a round hole of `radius` on its vertical
    centre line cut `depth` down from the top; `depth = size[2]` goes through."""
    size, at = np.asarray(size, float), np.asarray(at, float)
    top, through = size[2] / 2, depth >= size[2]
    floor = -top if through else top - depth
    high, low = top + 0.001, floor - 0.001 if through else floor   # 1 mm proud of each face it cuts
    raw, cutter = (bpy.data.objects.new(f"{name}_{k}", bpy.data.meshes.new(f"{name}_{k}")) for k in ("raw", "cut"))
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    bm.to_mesh(raw.data)
    bm.clear()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=radius, radius2=radius, depth=high - low)
    bmesh.ops.translate(bm, vec=(0, 0, (high + low) / 2), verts=bm.verts)
    bm.to_mesh(cutter.data)
    bm.clear()
    for obj in (raw, cutter):
        bpy.context.scene.collection.objects.link(obj)
    cut = raw.modifiers.new("cut", "BOOLEAN")
    cut.operation, cut.solver, cut.object = "DIFFERENCE", "EXACT", cutter
    mesh = bpy.data.meshes.new_from_object(raw.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    for obj in (raw, cutter):                                    # clean up: free the names, leave no strays
        bpy.data.objects.remove(obj, do_unlink=True)
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    assert all(e.is_manifold for e in bm.edges) and bm.calc_volume(signed=True) > 0, f"{name}: the cut is open"
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = at
    bpy.context.scene.collection.objects.link(obj)
    fa.visual(part, obj, material)
    n = fa.sides(radius, 0.0005)                            # the n-gon stays within 0.5 mm of the circle
    angle = 2 * np.pi * np.arange(n + 1) / n
    ray = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    edge = ray * np.min(size[:2] / 2 / np.maximum(np.abs(ray), 1e-9), axis=1, keepdims=True)
    corners = np.array([(x, y) for x in (-1, 1) for y in (-1, 1)]) * size[:2] / 2
    turn = np.arctan2(corners[:, 1], corners[:, 0]) % (2 * np.pi)
    for k in range(n):
        ring = [radius * ray[k], radius * ray[k + 1], edge[k], edge[k + 1],
                *corners[(turn > angle[k]) & (turn < angle[k + 1])]]
        fa.collide(part, name, "hull", points=[at + (x, y, z) for x, y in ring for z in (floor, top)])
    if not through:
        fa.collide(part, name, "box", size=[size[0] / 2, size[1] / 2, (floor + top) / 2],
                   pos=at + (0, 0, (floor - top) / 2))
    return obj
```

- Several holes in one plate: draw one tile per hole side by side, each its own call with its own `at`. A single wedge must not reach a second hole.
- A square hole or a slot needs no boolean: frame the opening with `fa.panels`.
- A cutter face that is coplanar with a plate face leaves the cut open. The 1 mm overshoot avoids that.

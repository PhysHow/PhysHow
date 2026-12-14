"""Shapes that make a visual solid and its collision pieces from the same dimensions (part
frame, metres).  Boxes, cylinders, spheres and capsules collide as MuJoCo primitives; solids
and shells of revolution and swept bars are cut into convex pieces, each within `GEOM_TOL` of
the visual surface both ways.  Other shapes use `visual` and `collide` directly.
"""

import bmesh
import numpy as np

from physhow.constants import GEOM_TOL
from .model import collide, mesh_object, visual

# Minimum sides of a drawn circle, so it looks round on camera.
VISUAL_SIDES = 64
# Vertices per quarter circle of a rounded edge or end.
ARC_STEPS = 6


# ------------------------------------------------------------------ geometry helpers


def sides(radius, sag=GEOM_TOL):
    """Fewest polygon sides n with r (1 - cos(pi / n)) <= `sag`."""
    if sag >= radius:
        return 3
    return max(3, int(np.ceil(np.pi / np.arccos(1.0 - sag / radius))))


def visual_sides(radius):
    return max(VISUAL_SIDES, sides(radius))


def sag(radius, n):
    """Chord depth of an n-gon inscribed in a circle of `radius`."""
    return radius * (1.0 - np.cos(np.pi / n))


def quat_matrix(quat):
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_from_z(axis):
    """The (w, x, y, z) rotation carrying +z onto `axis`."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    w = 1.0 + axis[2]
    if w < 1e-12:
        return (0.0, 1.0, 0.0, 0.0)
    quat = np.array([w, -axis[1], axis[0], 0.0])
    return tuple(quat / np.linalg.norm(quat))


def placed(vertices, at, quat):
    return np.asarray(vertices, float) @ quat_matrix(quat).T + np.asarray(at, float)


def box_mesh(size):
    """A box of full extents `size` about the origin: vertices and outward quads."""
    half = np.asarray(size, float) / 2.0
    vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return vertices, faces


def hull_mesh(points):
    """The convex hull of `points` as vertices and outward triangles."""
    bm = bmesh.new()
    for point in np.asarray(points, float):
        bm.verts.new(point)
    result = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    loose = {v for v in result["geom_interior"] + result["geom_unused"] if isinstance(v, bmesh.types.BMVert)}
    bmesh.ops.delete(bm, geom=list(loose), context="VERTS")
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.verts.index_update()
    vertices = np.array([v.co for v in bm.verts])
    faces = [[v.index for v in face.verts] for face in bm.faces]
    bm.free()
    return vertices, faces


def revolved(loop, n):
    """Closed solid from turning the (r, z) outline `loop` about z in `n` steps; on-axis
    points stay single vertices."""
    loop = np.asarray(loop, float)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    vertices, rings = [], []
    for r, z in loop:
        if r <= 0.0:
            rings.append([len(vertices)])
            vertices.append((0.0, 0.0, z))
        else:
            rings.append(list(range(len(vertices), len(vertices) + n)))
            vertices += [(r * np.cos(a), r * np.sin(a), z) for a in angles]
    faces = []
    for one, two in zip(rings, rings[1:] + rings[:1]):
        if len(one) == 1 and len(two) == 1:
            continue
        for k in range(n):
            k1 = (k + 1) % n
            if len(one) == 1:
                faces.append((one[0], two[k], two[k1]))
            elif len(two) == 1:
                faces.append((one[k], two[0], one[k1]))
            else:
                faces.append((one[k], two[k], two[k1], one[k1]))
    return np.array(vertices), faces


def outward(obj):
    """Wind every face of a closed mesh object outward."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def solid(part, name, vertices, faces, material):
    return visual(part, outward(mesh_object(name, vertices, faces, material)))


# ------------------------------------------------------------------ 2D profiles


def _inside(points, polygon):
    """Which of `points` (m x 2) lie inside the closed `polygon` (n x 2)."""
    x, y = points[:, 0:1], points[:, 1:2]
    a, b = polygon, np.roll(polygon, -1, axis=0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return (crosses & (x < at)).sum(axis=1) % 2 == 1


def _edge_distance(points, polygon):
    a, b = polygon, np.roll(polygon, -1, axis=0)
    d = b - a
    t = np.clip(((points[:, None, :] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-30), 0.0, 1.0)
    nearest = a + t[..., None] * d
    return np.linalg.norm(points[:, None, :] - nearest, axis=-1).min(axis=1)


def _hull2(points):
    """The convex hull of 2D points, counter-clockwise (monotone chain)."""
    points = sorted(set(map(tuple, np.round(points, 12))))
    if len(points) < 3:
        return np.array(points)

    def half(sequence):
        chain = []
        for p in sequence:
            while len(chain) >= 2:
                o, a = chain[-2], chain[-1]
                if (a[0] - o[0]) * (p[1] - o[1]) - (a[1] - o[1]) * (p[0] - o[0]) > 0:
                    break
                chain.pop()
            chain.append(p)
        return chain
    lower, upper = half(points), half(reversed(points))
    return np.array(lower[:-1] + upper[:-1])


def _clip(polygon, low, high):
    """The part of a closed (r, z) polygon between heights `low` and `high`."""
    def cut(poly, keep, edge):
        out = []
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            ia, ib = keep(a), keep(b)
            if ia:
                out.append(a)
            if ia != ib:
                t = (edge - a[1]) / (b[1] - a[1])
                out.append(a + t * (b - a))
        return np.array(out)
    return cut(cut(polygon, lambda p: p[1] >= low - 1e-12, low), lambda p: p[1] <= high + 1e-12, high)


def _stray(polygon):
    """How far a 2D polygon's convex hull stands outside it."""
    hull = _hull2(polygon)
    edges = np.concatenate([np.linspace(a, b, 9, endpoint=False) for a, b in zip(hull, np.roll(hull, -1, axis=0))])
    outside = ~_inside(edges, polygon)
    return float(_edge_distance(edges[outside], polygon).max()) if outside.any() else 0.0


def slices(section, stations, budget):
    """Greedy fewest `stations` cutting the (r, z) `section` into stretches within `budget` of convex."""
    stations = sorted(set(stations))
    cuts, start = [stations[0]], 0
    while start < len(stations) - 1:
        end = start + 1
        while end + 1 < len(stations) and _stray(_clip(section, stations[start], stations[end + 1])) <= budget:
            end += 1
        cuts.append(stations[end])
        start = end
    return cuts


def _sector_pieces(part, of, piece, n, at):
    """One hull per each of `n` sectors of the convex (r, z) `piece` turned about z, at `at`."""
    angles = np.linspace(0.0, 2.0 * np.pi, n + 1)
    for a, b in zip(angles, angles[1:]):
        points = [(r * np.cos(t), r * np.sin(t), z) for r, z in piece for t in (a, b)]
        collide(part, of, "hull", points=np.asarray(points) + np.asarray(at, float))


def _profile(profile):
    profile = np.asarray(profile, float)
    assert profile.ndim == 2 and profile.shape[1] == 2 and len(profile) >= 2, \
        "a profile is a list of (r, z) points"
    assert np.all(np.diff(profile[:, 1]) > 0.0), "a profile runs strictly upward in z"
    assert np.all(profile[:, 0] >= 0.0), "a profile stays off the far side of its axis"
    return profile


def _radius_at(polyline, z):
    """r of an (r, z) polyline at height z, extrapolated past its ends."""
    index = int(np.clip(np.searchsorted(polyline[:, 1], z) - 1, 0, len(polyline) - 2))
    (r0, z0), (r1, z1) = polyline[index], polyline[index + 1]
    return r0 + (z - z0) * (r1 - r0) / (z1 - z0)


def _offset_inward(polyline, distance):
    """The (r, z) polyline offset `distance` inward, normal to each segment."""
    d = np.diff(polyline, axis=0)
    normals = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.linalg.norm(d, axis=1)[:, None]
    out = []
    for i, point in enumerate(polyline):
        one, two = normals[max(i - 1, 0)], normals[min(i, len(normals) - 1)]
        mean = one + two
        mean /= np.linalg.norm(mean)
        out.append(point + mean * distance / float(mean @ one))
    return np.array(out)


# ------------------------------------------------------------------ primitives


def box(part, name, size, material, at=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)):
    """A box of full extents `size`, its centre `at`, turned by `quat`."""
    vertices, faces = box_mesh(size)
    obj = solid(part, name, placed(vertices, at, quat), faces, material)
    collide(part, name, "box", size=np.asarray(size, float) / 2.0, pos=at, quat=quat)
    return obj


def panels(part, name, boxes, material):
    """Axis-aligned boxes `(centre, full size)` drawn as one visual; they must not overlap."""
    vertices, faces = [], []
    for centre, size in boxes:
        v, f = box_mesh(size)
        faces += [tuple(i + len(vertices) for i in face) for face in f]
        vertices += (v + np.asarray(centre, float)).tolist()
    obj = solid(part, name, vertices, faces, material)
    for centre, size in boxes:
        collide(part, name, "box", size=np.asarray(size, float) / 2.0, pos=centre)
    return obj


def box_shell(part, name, size, wall, material, at=(0.0, 0.0, 0.0), open="+z", bottom=None):
    """Open box of outer extents `size` at `at`, face `open` missing, the opposite face `bottom`
    thick (default `wall`), the other four `wall` thick."""
    size = np.asarray(size, float)
    axis, sign = "xyz".index(open[1]), 1.0 if open[0] == "+" else -1.0
    floor = wall if bottom is None else bottom
    side_axes = [k for k in range(3) if k != axis]
    boxes = []
    # The closed face spans the footprint; the first two side walls run full length, the others fit between.
    centre = np.zeros(3)
    centre[axis] = -sign * (size[axis] / 2.0 - floor / 2.0)
    extent = size.copy()
    extent[axis] = floor
    boxes.append((centre, extent))
    rise = size[axis] - floor
    for index, k in enumerate(side_axes):
        for s in (-1.0, 1.0):
            centre = np.zeros(3)
            centre[axis] = sign * floor / 2.0
            centre[k] = s * (size[k] / 2.0 - wall / 2.0)
            extent = size.copy()
            extent[axis] = rise
            extent[k] = wall
            if index == 1:
                other = side_axes[0]
                extent[other] = size[other] - 2.0 * wall
            boxes.append((centre, extent))
    return panels(part, name, [(np.asarray(at, float) + c, e) for c, e in boxes], material)


def cylinder(part, name, radius, length, material, at=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0)):
    """A solid cylinder, its centre `at`, its axis along `axis`."""
    quat = quat_from_z(axis)
    vertices, faces = revolved([(0.0, -length / 2.0), (radius, -length / 2.0),
                                (radius, length / 2.0), (0.0, length / 2.0)], visual_sides(radius))
    obj = solid(part, name, placed(vertices, at, quat), faces, material)
    collide(part, name, "cylinder", size=[radius, length / 2.0], pos=at, quat=quat)
    return obj


def sphere(part, name, radius, material, at=(0.0, 0.0, 0.0)):
    n = visual_sides(radius)
    arc = [(radius * np.sin(t), -radius * np.cos(t)) for t in np.linspace(0.0, np.pi, n // 2 + 1)]
    vertices, faces = revolved(arc, n)
    obj = solid(part, name, placed(vertices, at, (1.0, 0.0, 0.0, 0.0)), faces, material)
    collide(part, name, "sphere", size=[radius], pos=at)
    return obj


def capsule(part, name, radius, start, end, material):
    """A capsule round the segment from `start` to `end`, the centres of its two ends."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    half = np.linalg.norm(end - start) / 2.0
    assert half > 0.0, f"capsule {name} has no length"
    n = visual_sides(radius)
    cap = np.linspace(0.0, np.pi / 2.0, n // 4 + 1)
    loop = [(radius * np.sin(t), -half - radius * np.cos(t)) for t in cap] \
        + [(radius * np.cos(t), half + radius * np.sin(t)) for t in cap]
    quat = quat_from_z(end - start)
    vertices, faces = revolved(loop, n)
    obj = solid(part, name, placed(vertices, (start + end) / 2.0, quat), faces, material)
    collide(part, name, "capsule", size=[radius, half], pos=(start + end) / 2.0, quat=quat)
    return obj


def block(part, name, points, material):
    """The convex hull of `points`, drawn and collided with as one piece."""
    vertices, faces = hull_mesh(points)
    obj = solid(part, name, vertices, faces, material)
    collide(part, name, "hull", points=vertices)
    return obj


# ------------------------------------------------------------------ turned shapes


def _turned(part, name, profile, budget, at, quat):
    """Collision pieces of the flat-ended solid of revolution of `profile`: a cylinder per straight
    run, otherwise a hull per stretch within `budget` of convex."""
    section = np.concatenate([[(0.0, profile[0, 1])], profile, [(0.0, profile[-1, 1])]])
    straight = [k for k in range(len(profile) - 1) if profile[k, 0] == profile[k + 1, 0] > 0.0]
    ends = sorted({profile[0, 1], profile[-1, 1]} | {profile[k + j, 1] for k in straight for j in (0, 1)})
    for low, high in zip(ends, ends[1:]):
        if any(profile[k, 1] == low and profile[k + 1, 1] == high for k in straight):
            collide(part, name, "cylinder", size=[_radius_at(profile, low), (high - low) / 2.0],
                    pos=placed([[0.0, 0.0, (low + high) / 2.0]], at, quat)[0], quat=quat)
            continue
        cuts = slices(section, [z for z in profile[:, 1] if low <= z <= high], budget)
        for one, two in zip(cuts, cuts[1:]):
            piece = _clip(section, one, two)
            n = sides(piece[:, 0].max())
            angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
            points = [(r * np.cos(t), r * np.sin(t), z) for r, z in piece if r > 0.0 for t in angles] \
                + [(0.0, 0.0, z) for z in {z for r, z in piece if r <= 0.0}]
            collide(part, name, "hull", points=placed(points, at, quat))


def revolve_solid(part, name, profile, material, at=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0)):
    """Flat-ended solid of revolution about `axis` through `at`; `profile` is (r, z) bottom to top."""
    profile = _profile(profile)
    quat = quat_from_z(axis)
    section = np.concatenate([[(0.0, profile[0, 1])], profile, [(0.0, profile[-1, 1])]])
    r_max = profile[:, 0].max()
    vertices, faces = revolved(section, visual_sides(r_max))
    obj = solid(part, name, placed(vertices, at, quat), faces, material)
    _turned(part, name, profile, GEOM_TOL - sag(r_max, visual_sides(r_max)), at, quat)
    return obj


def revolve_shell(part, name, profile, wall, bottom, material, at=(0.0, 0.0, 0.0), lip="round"):
    """Shell of revolution about the vertical through `at`, open at the top: outer `profile` (r, z)
    from z = 0 up, wall `wall` thick normal to it, solid base `bottom` thick, top edge round or flat.
    Collides as a solid of revolution below the base and rings of sector hulls above it."""
    profile = _profile(profile)
    top = profile[-1, 1]
    assert profile[0, 1] == 0.0 and wall > 0.0 and 0.0 < bottom < top - wall, \
        f"{name}: a shell's profile starts at z = 0 and its base ends below its top"
    inner = _offset_inward(profile, wall)
    stop = top - wall / 2.0 if lip == "round" else top
    assert lip in ("round", "flat"), f"{name}: a lip is round or flat, not {lip!r}"
    outer_wall = profile[profile[:, 1] < stop]
    inner_wall = inner[(inner[:, 1] > bottom) & (inner[:, 1] < stop)]
    r_out, r_in = _radius_at(profile, stop), _radius_at(inner, stop)
    assert _radius_at(inner, bottom) > 0.0 and np.all(inner_wall[:, 0] > 0.0), \
        f"{name}: the wall is thicker than the shell is wide"
    rim = [(r_out, stop)]
    if lip == "round":
        middle, across = (r_out + r_in) / 2.0, (r_out - r_in) / 2.0
        rim = [(middle + across * np.cos(t), stop + wall / 2.0 * np.sin(t))
               for t in np.linspace(0.0, np.pi, 2 * ARC_STEPS + 1)]
    else:
        rim.append((r_in, stop))
    outside = [tuple(p) for p in outer_wall] + rim
    inside = [tuple(p) for p in inner_wall[::-1]] + [(_radius_at(inner, bottom), bottom)]
    section = np.array([(0.0, 0.0)] + outside + inside + [(0.0, bottom)])
    r_max = profile[:, 0].max()
    vertices, faces = revolved(section, visual_sides(r_max))
    obj = solid(part, name, vertices + np.asarray(at, float), faces, material)

    # The solid base below z = bottom.
    base = np.concatenate([profile[profile[:, 1] < bottom], [(_radius_at(profile, bottom), bottom)]])
    at = np.asarray(at, float)
    _turned(part, name, base, GEOM_TOL - sag(r_max, visual_sides(r_max)), at, (1.0, 0.0, 0.0, 0.0))
    # The wall: stretches within GEOM_TOL of convex less the larger of the sectors' inner chord
    # and the drawn polygon's chord.
    n = sides(r_max)
    chord = max(sag(r_in, n), sag(r_max, visual_sides(r_max)))
    wall_section = np.array([(_radius_at(profile, bottom), bottom)]
                            + [p for p in outside if p[1] > bottom] + inside)
    stations = [bottom, stop, top] + [z for _, z in outside if z > bottom] + [z for _, z in inside]
    cuts = slices(wall_section, [z for z in stations if bottom <= z <= top], GEOM_TOL - chord)
    for low, high in zip(cuts, cuts[1:]):
        _sector_pieces(part, name, _clip(wall_section, low, high), n, at)
    return obj


# ------------------------------------------------------------------ swept bars


def _frames(path):
    """Unit tangents and two twist-free normals along a polyline."""
    tangents = np.gradient(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    seed = np.eye(3)[np.argmin(np.abs(tangents[0]))]
    normal = np.cross(tangents[0], seed)
    normal /= np.linalg.norm(normal)
    normals = []
    for i, tangent in enumerate(tangents):
        if i:
            normal = normal - (normal @ tangent) * tangent
            normal /= np.linalg.norm(normal)
        normals.append(normal)
    normals = np.array(normals)
    return tangents, normals, np.cross(tangents, normals)


def _greedy(path, budget):
    """Greedy cut indices so each stretch stays within `budget` of its end-to-end segment."""
    cuts, start = [0], 0
    while start < len(path) - 1:
        end = start + 1
        while end + 1 < len(path):
            a, b = path[start], path[end + 1]
            d = (b - a) / np.linalg.norm(b - a)
            middle = path[start:end + 2] - a
            if np.linalg.norm(middle - np.outer(middle @ d, d), axis=1).max() > budget:
                break
            end += 1
        cuts.append(end)
        start = end
    return cuts


def _stretches(path, budget):
    """`_greedy` cuts with the last stretch also maximal, so the leftover falls in the middle."""
    last = len(path) - 1 - _greedy(path[::-1], budget)[1]
    if last <= 0:
        return [0, len(path) - 1]
    return _greedy(path[:last + 1], budget) + [len(path) - 1]


def sweep(part, name, path, radius, material, ends="flat"):
    """Round bar of `radius` along the smooth centre line `path` (n x 3), ends flat or round.
    Collides as a capsule per near-straight stretch; a flat end's stretch is a cylinder."""
    path = np.asarray(path, float)
    assert ends in ("flat", "round"), f"{name}: ends are flat or round, not {ends!r}"
    tangents, normals, binormals = _frames(path)
    n = max(24, sides(radius))
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    vertices, rings = [], []

    def add_ring(centre, normal, binormal, r):
        rings.append(list(range(len(vertices), len(vertices) + n)))
        vertices.extend(centre + r * (ring[:, :1] * normal + ring[:, 1:] * binormal))

    def add_point(point):
        rings.append([len(vertices)])
        vertices.append(point)

    # A rounded end is a quarter circle of rings closing on a tip point.
    caps = np.linspace(0.0, np.pi / 2.0, ARC_STEPS + 1)[1:-1]
    if ends == "flat":
        add_point(path[0])
    else:
        add_point(path[0] - radius * tangents[0])
        for t in caps:
            add_ring(path[0] - radius * np.cos(t) * tangents[0], normals[0], binormals[0], radius * np.sin(t))
    for point, normal, binormal in zip(path, normals, binormals):
        add_ring(point, normal, binormal, radius)
    if ends == "flat":
        add_point(path[-1])
    else:
        for t in caps[::-1]:
            add_ring(path[-1] + radius * np.cos(t) * tangents[-1], normals[-1], binormals[-1], radius * np.sin(t))
        add_point(path[-1] + radius * tangents[-1])
    faces = []
    for one, two in zip(rings, rings[1:]):
        for k in range(n):
            k1 = (k + 1) % n
            if len(one) == 1:
                faces.append((one[0], two[k1], two[k]))
            elif len(two) == 1:
                faces.append((one[k], one[k1], two[0]))
            else:
                faces.append((one[k], one[k1], two[k1], two[k]))
    obj = solid(part, name, np.array(vertices), faces, material)
    # Budget: GEOM_TOL less the drawn ring's chord depth.
    cuts = _stretches(path, GEOM_TOL - sag(radius, n))
    for index, (i, j) in enumerate(zip(cuts, cuts[1:])):
        a, b = path[i], path[j]
        flat = ends == "flat" and index in (0, len(cuts) - 2)
        collide(part, name, "cylinder" if flat else "capsule", size=[radius, np.linalg.norm(b - a) / 2.0],
                pos=(a + b) / 2.0, quat=quat_from_z(b - a))
    return obj

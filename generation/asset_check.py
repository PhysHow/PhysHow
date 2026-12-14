"""V1 compares visual surfaces and collision geometry in both directions."""

import argparse
import json
from pathlib import Path
import time
import traceback

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import warp as wp

from physhow import constants
from physhow.sim.objects import Object

# Points sampled on each body's surface, either way, besides the vertices.
SAMPLES = 20000
SEED = 0

wp.config.log_level = wp.LOG_WARNING
DEVICE = "cuda"


def _mesh(model, geom):
    """A mesh geom's vertices and triangles in its own frame."""
    assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH, f"{model.geom(geom).name} is not a mesh"
    mesh = model.geom_dataid[geom]
    first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    face, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    return model.mesh_vert[first:first + count].astype(float), model.mesh_face[face:face + faces]


def _frame(data, geom):
    return data.geom_xpos[geom].copy(), data.geom_xmat[geom].reshape(3, 3).copy()


def _area(vertices, faces):
    triangles = vertices[faces]
    return np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) / 2.0


def _area_samples(vertices, faces, count, rng):
    """`count` points spread by area over the triangles, plus the vertices they use."""
    triangles = vertices[faces]
    area = _area(vertices, faces)
    chosen = rng.choice(len(faces), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    t = triangles[chosen]
    return np.concatenate([t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0]),
                           vertices[np.unique(faces)]])


@wp.func
def _squared(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, p: wp.vec3d):
    """Squared distance from `p` to the triangle `abc` (Ericson, Real-Time Collision Detection 5.1.5)."""
    zero = wp.float64(0.0)
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3 = wp.dot(ab, ap), wp.dot(ac, ap), wp.dot(ab, bp)
    d4, d5, d6 = wp.dot(ac, bp), wp.dot(ab, cp), wp.dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    if d1 <= zero and d2 <= zero:
        return wp.length_sq(ap)
    if d3 >= zero and d4 <= d3:
        return wp.length_sq(bp)
    if d6 >= zero and d5 <= d6:
        return wp.length_sq(cp)
    if vc <= zero and d1 >= zero and d3 <= zero:
        return wp.length_sq(ap - ab * (d1 / (d1 - d3)))
    if vb <= zero and d2 >= zero and d6 <= zero:
        return wp.length_sq(ap - ac * (d2 / (d2 - d6)))
    if va <= zero and d4 >= d3 and d5 >= d6:
        return wp.length_sq(bp - (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))))
    return wp.length_sq(ap - ab * (vb / (va + vb + vc)) - ac * (vc / (va + vb + vc)))


@wp.kernel
def _distance(mesh: wp.uint64, vertices: wp.array(dtype=wp.vec3d), faces: wp.array(dtype=wp.int32),
              points: wp.array(dtype=wp.vec3d), distance: wp.array(dtype=wp.float64)):
    i = wp.tid()
    p = points[i]
    q = wp.vec3(p)
    hit = wp.mesh_query_point_no_sign(mesh, q, 1.0e6)
    # The float32 closest point lies on the surface: its distance bounds the triangles to measure in float64.
    reach = wp.length(wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v) - q) + 1.0e-6
    near = wp.mesh_query_aabb(mesh, q - wp.vec3(reach), q + wp.vec3(reach))
    best = wp.float64(1.0e30)
    face = int(0)
    while wp.mesh_query_aabb_next(near, face):
        best = wp.min(best, _squared(vertices[faces[3 * face]], vertices[faces[3 * face + 1]],
                                     vertices[faces[3 * face + 2]], p))
    distance[i] = wp.sqrt(best)


@wp.kernel
def _inside(mesh: wp.uint64, points: wp.array(dtype=wp.vec3d), inside: wp.array(dtype=bool)):
    i = wp.tid()
    inside[i] = wp.mesh_query_point_sign_winding_number(mesh, wp.vec3(points[i]), 1.0e6).sign < 0.0


class _Bvh:
    """Triangles of positive area on the device: each point's exact distance to them, and whether its winding
    number puts it inside."""

    def __init__(self, vertices, faces):
        faces = faces[_area(vertices, faces) > 0.0]
        self.vertices = wp.array(vertices, dtype=wp.vec3d, device=DEVICE)
        self.faces = wp.array(faces.ravel(), dtype=wp.int32, device=DEVICE)
        self.mesh = wp.Mesh(wp.array(vertices, dtype=wp.vec3, device=DEVICE), self.faces, support_winding_number=True)

    def distance(self, points):
        distance = wp.empty(len(points), dtype=wp.float64, device=DEVICE)
        wp.launch(_distance, len(points), inputs=[self.mesh.id, self.vertices, self.faces,
                                                  wp.array(points, dtype=wp.vec3d, device=DEVICE)],
                  outputs=[distance], device=DEVICE)
        return distance.numpy()

    def inside(self, points):
        inside = wp.empty(len(points), dtype=bool, device=DEVICE)
        wp.launch(_inside, len(points), inputs=[self.mesh.id, wp.array(points, dtype=wp.vec3d, device=DEVICE)],
                  outputs=[inside], device=DEVICE)
        return inside.numpy()


def _joined(meshes):
    """`(vertices, faces)` pairs as one."""
    offsets = np.cumsum([0] + [len(vertices) for vertices, _ in meshes[:-1]])
    return (np.concatenate([vertices for vertices, _ in meshes]),
            np.concatenate([faces + offset for (_, faces), offset in zip(meshes, offsets)]))


class Piece:
    """One collision geom in the world as MuJoCo collides it: its signed distance and its surface."""

    def __init__(self, model, data, geom):
        self.name = model.geom(geom).name
        self.kind = mujoco.mjtGeom(int(model.geom_type[geom]))
        self.size = model.geom_size[geom].copy()
        self.pos, self.rot = _frame(data, geom)
        if self.kind == mujoco.mjtGeom.mjGEOM_MESH:
            vertices, _ = _mesh(model, geom)
            hull = ConvexHull(vertices)
            faces = hull.simplices.copy()
            # Wound outward, so the winding number tells inside.
            corner = vertices[faces]
            normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
            inward = np.einsum("ij,ij->i", normal, hull.equations[:, :3]) < 0.0
            faces[inward] = faces[inward, ::-1]
            self.vertices, self.faces = vertices, faces

    def local(self, points):
        return (points - self.pos) @ self.rot

    def signed(self, points):
        """Exact signed distance of a primitive."""
        p = self.local(points)
        r = self.size
        if self.kind == mujoco.mjtGeom.mjGEOM_BOX:
            q = np.abs(p) - r
            return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
        if self.kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            return np.linalg.norm(p, axis=1) - r[0]
        if self.kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            q = p.copy()
            q[:, 2] -= np.clip(p[:, 2], -r[1], r[1])
            return np.linalg.norm(q, axis=1) - r[0]
        if self.kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            q = np.stack([np.linalg.norm(p[:, :2], axis=1) - r[0], np.abs(p[:, 2]) - r[1]], axis=1)
            return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
        raise ValueError(f"{self.name}: no signed distance for {self.kind.name}")

    def surface(self, count, rng):
        """Points on the piece's surface, in the world."""
        r = self.size
        if self.kind == mujoco.mjtGeom.mjGEOM_MESH:
            local = _area_samples(self.vertices, self.faces, count, rng)
        elif self.kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = rng.uniform(-1.0, 1.0, (count, 3)) * r
            axis = rng.choice(3, size=count, p=[r[1] * r[2], r[0] * r[2], r[0] * r[1]] / (r[1] * r[2] + r[0] * r[2] + r[0] * r[1]))
            local[np.arange(count), axis] = np.sign(rng.uniform(-1.0, 1.0, count)) * r[axis]
            local = np.concatenate([local, np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * r])
        else:
            direction = rng.normal(size=(count, 3))
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            if self.kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                local = direction * r[0]
            elif self.kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                angle = rng.uniform(0.0, 2.0 * np.pi, count)
                side = np.stack([r[0] * np.cos(angle), r[0] * np.sin(angle), rng.uniform(-r[1], r[1], count)], axis=1)
                cap = direction * r[0]
                cap[:, 2] += np.sign(cap[:, 2]) * r[1]
                local = np.where((rng.random(count) < r[1] / (r[1] + r[0]))[:, None], side, cap)
            elif self.kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                angle = rng.uniform(0.0, 2.0 * np.pi, count)
                ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)
                side = np.column_stack([r[0] * ring, rng.uniform(-r[1], r[1], count)])
                disc = np.column_stack([r[0] * np.sqrt(rng.random(count))[:, None] * ring,
                                        np.sign(rng.uniform(-1.0, 1.0, count)) * r[1]])
                local = np.where((rng.random(count) < r[1] / (r[1] + r[0] / 2.0))[:, None], side, disc)
            else:
                raise ValueError(f"{self.name}: no surface for {self.kind.name}")
        return self.pos + local @ self.rot.T


def _distance_to(pieces, points):
    """Each point's distance to the union of `pieces`, m: 0 inside one."""
    best = np.full(len(points), np.inf)
    hulls = [piece for piece in pieces if piece.kind == mujoco.mjtGeom.mjGEOM_MESH]
    if hulls:
        # All hulls as one mesh: a point inside any has winding number at least 1.
        bvh = _Bvh(*_joined([(piece.pos + piece.vertices @ piece.rot.T, piece.faces) for piece in hulls]))
        best = np.where(bvh.inside(points), 0.0, bvh.distance(points))
    for piece in pieces:
        if piece.kind != mujoco.mjtGeom.mjGEOM_MESH:
            best = np.minimum(best, np.maximum(piece.signed(points), 0.0))
    return best


def v1(asset_dir, tol=constants.GEOM_TOL):
    """V1 of the asset fixed at the origin: `{"ok", "visible_to_collision_mm",
    "collision_to_visual_mm", "lines"}`, worst over its bodies."""
    spec = mujoco.MjSpec()
    Object(Path(asset_dir).name, asset_dir, fixed=True).build(spec, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rng = np.random.default_rng(SEED)
    collision = [g for g in range(model.ngeom) if model.geom_group[g] == constants.COLLISION_GROUP]
    visual = [g for g in range(model.ngeom) if model.geom_group[g] == constants.VISUAL_GROUP]
    lines, seen_worst, hidden_worst = [], 0.0, 0.0
    for body in range(1, model.nbody):
        name = model.body(body).name
        meshes = [(pos + vertices @ rot.T, faces)
                  for g in visual if model.geom_bodyid[g] == body
                  for (vertices, faces), (pos, rot) in [(_mesh(model, g), _frame(data, g))]]
        solids = [Piece(model, data, g) for g in collision if model.geom_bodyid[g] == body]
        if not solids:      # nothing, or a drawn-only part nothing touches
            continue
        if not meshes:
            lines.append(f"{name}: no visual")
            seen_worst = hidden_worst = np.inf
            continue
        area = np.array([_area(*mesh).sum() for mesh in meshes])
        drawn = [_area_samples(*mesh, max(1, int(SAMPLES * area[index] / area.sum())), rng)
                 for index, mesh in enumerate(meshes)]
        source = np.repeat(np.arange(len(meshes)), [len(points) for points in drawn])
        drawn = np.concatenate(drawn)
        bvhs = [_Bvh(*mesh) for mesh in meshes]
        hidden = np.zeros(len(drawn), bool)
        for index, bvh in enumerate(bvhs):
            hidden |= bvh.inside(drawn) & (source != index)
        points = drawn[~hidden]
        far = _distance_to(solids, points)
        at = int(np.argmax(far))
        seen = float(far[at])
        lines.append(f"{name}: visible surface ({len(points)} points) to collision at most "
                     f"{1000 * seen:.3f} mm, at {np.round(points[at], 4).tolist()}")

        drawn = [piece.surface(max(1, SAMPLES // len(solids)), rng) for piece in solids]
        surface = np.concatenate(drawn)
        owner = np.repeat([piece.name for piece in solids], [len(points) for points in drawn])
        inside = np.zeros(len(surface), bool)
        for bvh in bvhs:
            inside |= bvh.inside(surface)
        gap = np.where(inside, 0.0, _Bvh(*_joined(meshes)).distance(surface))
        at = int(np.argmax(gap))
        hidden = float(gap[at])
        lines.append(f"{name}: collision surface ({len(surface)} points) to visual at most "
                     f"{1000 * hidden:.3f} mm, on {owner[at]} at {np.round(surface[at], 4).tolist()}")
        seen_worst, hidden_worst = max(seen_worst, seen), max(hidden_worst, hidden)
    return {"ok": seen_worst <= tol and hidden_worst <= tol, "visible_to_collision_mm": 1000 * seen_worst,
            "collision_to_visual_mm": 1000 * hidden_worst, "lines": lines}


def measure_assets(path):
    """Run V1 once per distinct asset in the scene."""
    scene = json.loads((path / "scene.json").read_text())
    found = {}
    for model in sorted({path / obj["model"] for obj in scene["objects"]}):
        try:
            found[model.name] = v1(model)
        except Exception as error:
            traceback.print_exc()
            found[model.name] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        print(f"V1 {model.name}: {'ok' if found[model.name]['ok'] else 'over tolerance or failed'}", flush=True)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="+", type=Path, help="built asset directories")
    for directory in parser.parse_args().assets:
        start = time.perf_counter()
        result = v1(directory)
        print(f"{directory}: {'ok' if result['ok'] else 'FAIL'}  visible->collision "
              f"{result['visible_to_collision_mm']:.3f} mm, collision->visual {result['collision_to_visual_mm']:.3f} mm "
              f"({time.perf_counter() - start:.1f} s)")
        for line in result["lines"]:
            print("  " + line)


if __name__ == "__main__":
    main()

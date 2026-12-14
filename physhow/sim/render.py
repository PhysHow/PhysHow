"""Offscreen rendering of a run from the cameras `physhow.sim.cameras` chooses."""

import mujoco
import numpy as np

from physhow import constants
from physhow.deadline import check_deadline
from physhow.sim.cameras import CAMERA_DETAIL_DISTANCE, CAMERA_FOVY, VIDEO_HEIGHT, VIEW_WIDTH, Cameras, box_bounds


def camera_options():
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[constants.VISUAL_GROUP] = 1
    options.sitegroup[:] = 0
    return options


def render_rgb(world, renderer, camera, options):
    """Draw the physical scene and any visible marks kept by the task."""
    world.robot.dress(world.data)
    renderer.update_scene(world.data, camera=camera, scene_option=options)
    draw = getattr(world.physics, "draw", None)
    if draw is not None:
        draw(world.state, renderer.scene)
    return renderer.render()


def collision_geoms(model, bodies):
    """The collision geom ids of a set of body ids."""
    bodies = set(bodies)
    return [geom for geom in range(model.ngeom)
            if model.geom_bodyid[geom] in bodies
            and (model.geom_contype[geom] or model.geom_conaffinity[geom])]


def geom_bounds(model, data, geoms):
    """The world-frame box of the geoms."""
    mat = data.geom_xmat[geoms].reshape(-1, 3, 3)
    local = model.geom_aabb[geoms]
    return box_bounds(data.geom_xpos[geoms] + np.einsum("nij,nj->ni", mat, local[:, :3]), mat, local[:, 3:])


class Frame:
    """One MuJoCo frame as `physhow.sim.cameras` reads it: contacts are the geoms that penetrate each other."""

    def __init__(self, renderer, data):
        model, robot = renderer.world.model, renderer.world.robot
        self.renderer, self.data = renderer, data
        self.tool = data.site_xpos[robot.site].copy()
        self.root = data.xpos[min(robot.bodies)].copy()  # MuJoCo numbers bodies parents first
        self.contacts = [(contact.pos.copy(), tuple(contact.geom.tolist()),
                          tuple(model.geom_bodyid[contact.geom].tolist()))
                         for contact in data.contact[:data.ncon] if contact.dist < 0]

    def bounds(self, geoms):
        return geom_bounds(self.renderer.world.model, self.data, np.asarray(geoms, int))

    def blockers(self, starts, ends):
        """Per line, the body of the first drawn geom from its start to its end, and its distance, m; else
        `(None, None)`."""
        model, found = self.renderer.world.model, []
        hit = np.zeros(1, np.int32)
        for start, end in zip(starts, ends):
            length = float(np.linalg.norm(end - start))
            along = mujoco.mj_ray(model, self.data, start, (end - start) / length, self.renderer.options.geomgroup,
                                  1, -1, hit)
            found.append((None, None) if along < 0 or along >= length else (int(model.geom_bodyid[hit[0]]), along))
        return found


class Renderer:
    """The film's `physhow.sim.cameras.Cameras` drawn by MuJoCo."""

    def __init__(self, world, film=None):
        self.world = world
        self.options = camera_options()
        model, robot = world.model, world.robot

        def frames():
            for data in ([world.data] if film is None else posed(model, film)):
                check_deadline(world.deadline)
                yield Frame(self, data)

        movable = robot.hand.union(*(world.body_ids(name) for name, obj in world.objects.items() if not obj.fixed))
        self.views = Cameras(frames, robot.bodies, robot.hand, movable, collision_geoms(model, robot.bodies),
                             constants.CONTROL_FREQ)
        lookat, azimuth, elevation, distance, self.wide_fovy = self.views.wide
        self.wide = mujoco.MjvCamera()
        self.wide.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.wide.lookat[:], self.wide.azimuth, self.wide.elevation, self.wide.distance = \
            lookat, azimuth, elevation, distance
        self.detail = mujoco.MjvCamera()
        self.detail.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.detail.distance = CAMERA_DETAIL_DISTANCE
        self.renderer = mujoco.Renderer(model, height=VIDEO_HEIGHT, width=VIEW_WIDTH)
        self.cameras = {}

    def render(self, frame=0, draw=True):
        """One RGB uint8 frame of both views (None unless `draw`); `frame` picks the detail view's
        pan step.  `cameras` then holds each view's world-frame `position`, unit `forward` and
        `up`, and `fovy`, degrees."""
        views = self.views
        self.detail.azimuth, self.detail.elevation = views.pan[min(frame, len(views.pan) - 1)]
        self.detail.lookat[:] = views.lookat[min(frame, len(views.lookat) - 1)]
        self.cameras = views.at(frame)
        if not draw:
            return None
        frames = []
        for camera, fovy in ((self.wide, self.wide_fovy), (self.detail, CAMERA_FOVY)):
            # A free camera sees with the model's field of view.
            self.world.model.vis.global_.fovy = fovy
            frames.append(render_rgb(self.world, self.renderer, camera, self.options))
        self.world.model.vis.global_.fovy = CAMERA_FOVY
        return np.concatenate(frames, axis=1)

    def close(self):
        self.renderer.close()


def posed(model, film):
    """Yield one data forwarded to each configuration of `film` in turn."""
    data = mujoco.MjData(model)
    for qpos in film:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        yield data


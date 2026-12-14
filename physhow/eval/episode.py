"""One evaluation episode: the world a policy drives, its record and its verdict.

The judge's monitor reads every control frame and ends the episode at the frame it reports
success or damage (`physhow.judge`), as for a solution (`physhow.run`).  Giving up, a spent
budget or a physics error also ends it.

Writes `scene.json` (the instance, as `physhow.run` writes it), `observations/`, `result.json`,
`episode.hdf5`, `timeline.json` and `video.mp4`.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from physhow.env import Env, write_scene
from physhow.eval.robot import Cameras
from physhow.io.episode import write_episode
from physhow.io.video import Video, replay
from physhow.sim.render import Renderer
from physhow.robot.model import PREFIX, ROBOT
from physhow.sim.state import State
from physhow.sim.stepping import PhysicsViolation
from physhow.judge import Ended, Timeline


class _PolicyTimeline(Timeline):
    """Judge the last permitted control frame before applying the time limit."""

    def __init__(self, world, task, sim_seconds):
        super().__init__(world, task)
        self.max_frames = math.floor(sim_seconds * self.fps)

    @property
    def elapsed_frames(self):
        # The first sample is the initial state.
        return max(0, len(self.qpos) - 1)

    def frame(self, qpos=None, time_s=None):
        super().frame(qpos, time_s)
        if self.elapsed_frames >= self.max_frames:
            self.end("sim_budget")


class Episode:
    def __init__(self, env, out, *, seed, sim_seconds):
        self.env, self.out = Env(env), Path(out)
        self.task = self.env.task
        (self.out / "observations").mkdir()
        self.world, self.scene = self.env.open(seed)
        write_scene(self.world, self.out / "scene.json")
        self.cameras = Cameras(self.world)
        self.recorder = self.world.recorder = _PolicyTimeline(self.world, self.task, sim_seconds)
        self.recorder.phase = "start"
        self.used = {"actions": 0, "calls": 0}
        self.observations = 0
        self.started_wall = time.time()
        self.result = None
        if not self.scene["ok"]:
            self.finish(f"scene_{self.scene['stage']}", note="; ".join(self.scene["said"]))
        else:
            self.run(self.recorder.frame)

    def sim_seconds(self):
        return self.frame() / self.recorder.fps

    def frame(self):
        """The index of the latest recorded frame (also the video's)."""
        return self.recorder.elapsed_frames

    def save(self, pictures):
        """Write `{camera: image}` as `observations/<index>_<camera>.png`; their paths."""
        index = self.observations
        self.observations += 1
        paths = {}
        for camera, image in pictures.items():
            paths[camera] = self.out / "observations" / f"{index:03d}_{camera}.png"
            Image.fromarray(image).save(paths[camera])
        return paths

    def run(self, step, *args):
        """`step(*args)`, ending the episode where the monitor ends it (`Ended`), the physics
        fails or the simulated seconds run out; what it returned, None where it ended."""
        try:
            return step(*args)
        except Ended as ended:
            self.finish(ended.reason)
        except PhysicsViolation as violation:
            self.finish("physics_error", note=str(violation))

    def finish(self, reason, note=""):
        """End the episode with `reason` (the first one counts) as the world stands and write the
        record; it succeeded where the monitor reported success, `unmet` reads the last frame."""
        if self.result is not None:
            return self.result
        world = self.world
        self.result = {"env": str(self.env.dir), "success": self.recorder.ended == "success", "reason": reason,
                       "note": note, "unmet": list(self.recorder.unmet) if self.scene["ok"] else None,
                       "robot_touching": sorted({contact.b.partition("/")[0] for contact in State(world).contacts(ROBOT)
                                                 if contact.dist < 0.0 and not contact.b.startswith(PREFIX)}),
                       "damage": [{"rule": rule, "frame": frame} for rule, frame in self.recorder.broken.items()],
                       "used": dict(self.used), "sim_seconds": self.sim_seconds(),
                       "wall_seconds": round(time.time() - self.started_wall, 1),
                       "observations": self.observations}
        (self.out / "result.json").write_text(json.dumps(self.result, indent=2) + "\n")
        if self.scene["ok"]:
            self.recorder.write(self.out / "timeline.json")
            write_episode(self.out / "episode.hdf5", self.recorder, world, self.task.name, str(self.out / "scene.json"))
        return self.result

    def film(self):
        """`video.mp4`: the review view above the policy's cameras, two to a row; closes the cameras."""
        world, recorder = self.world, self.recorder
        review = video = None
        try:
            if not recorder.qpos:
                return
            review = Renderer(world, recorder.qpos)
            video = Video(self.out / "video.mp4")
            for frame in replay(world, recorder):
                top = review.render(frame)
                video.append(np.concatenate([top, *_rows([self.cameras.rgb(camera) for camera in self.cameras.names],
                                                         top.shape[1] // 2)], axis=0))
        finally:
            if video is not None:
                video.close()
            if review is not None:
                review.close()
            self.cameras.close()


def _rows(pictures, width):
    """`pictures` two to a row, each scaled to `width`, empty cells black."""
    scaled = [_scaled(picture, width) for picture in pictures]
    rows = []
    for pair in (scaled[i:i + 2] for i in range(0, len(scaled), 2)):
        height = max(picture.shape[0] for picture in pair)
        row = np.zeros((height, 2 * width, 3), np.uint8)
        for column, picture in enumerate(pair):
            row[:picture.shape[0], column * width:(column + 1) * width] = picture
        rows.append(row)
    return rows


def _scaled(rgb, width):
    height = round(rgb.shape[0] * width / rgb.shape[1])
    return np.asarray(Image.fromarray(rgb).resize((width, height), Image.BILINEAR))


def rounded(value):
    """`value` for JSON: floats rounded to 4 places, numpy numbers made plain."""
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4)
    if isinstance(value, np.integer):
        return int(value)
    return value

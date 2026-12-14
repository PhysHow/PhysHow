"""`video.mp4`, shot after the run from the configurations the recorder kept, and `cameras.json`."""

import json

import imageio.v2 as imageio
import numpy as np

from physhow import constants
from physhow.deadline import check_deadline
from physhow.sim.cameras import VIDEO_HEIGHT, VIEW_WIDTH
from physhow.sim.render import Renderer


class Video:
    """An H.264 file at the control rate, encoded frame by frame as they arrive."""

    def __init__(self, path, threads=None):
        """`threads` caps the encoder's threads."""
        self.writer = imageio.get_writer(path, format="FFMPEG", mode="I",
                                         fps=constants.CONTROL_FREQ, codec="libx264",
                                         macro_block_size=1,
                                         ffmpeg_params=["-crf", "28"] + ([] if threads is None else ["-threads", str(threads)]))

    def append(self, frame):
        self.writer.append_data(np.asarray(frame, np.uint8))

    def close(self):
        self.writer.close()


def replay(world, recorder):
    """Pose the world and restore the task's visible state at each recorded frame."""
    variables = world.vars
    try:
        for frame, values in enumerate(recorder.qpos):
            check_deadline(world.deadline)
            world.data.qpos[:] = values
            world.forward_checked("film", frame)
            if hasattr(world.physics, "draw"):
                world.vars = json.loads(recorder.vars[frame])
            yield frame
    finally:
        world.vars = variables


def write_film(out, world, recorder):
    """Shoot `out/video.mp4` from the configurations `recorder` kept, at VIDEO_SPEED times real
    time, and write `out/cameras.json` for every recorded frame:
    `fps`, one view's `width` and `height`, px, and per view (`wide`, `detail`) per frame the
    camera's world-frame `position`, `forward`, `up` and vertical `fovy`, degrees."""
    check_deadline(world.deadline)
    renderer = Renderer(world, recorder.qpos)
    video = Video(out / "video.mp4")
    views = {}
    try:
        for frame in replay(world, recorder):
            rgb = renderer.render(frame, draw=frame % constants.VIDEO_SPEED == 0)
            check_deadline(world.deadline)
            if rgb is not None:
                video.append(rgb)
            for name, camera in renderer.cameras.items():
                views.setdefault(name, []).append(camera)
    finally:
        video.close()
        renderer.close()
    cameras = {"fps": constants.CONTROL_FREQ, "width": VIEW_WIDTH, "height": VIDEO_HEIGHT, "views": views}
    (out / "cameras.json").write_text(json.dumps(cameras) + "\n")

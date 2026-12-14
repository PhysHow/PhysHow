"""`episode.hdf5`: the recorded trajectory, in the robomimic layout."""

import h5py
import numpy as np


def write_episode(path, recorder, world, task, scene):
    """`data/demo_0/`: `obs/qpos`, `obs/time` (s), `obs/vars` (JSON strings), `action`
    (`World.action`, column names in its `columns` attribute), and the per-frame tags `step`,
    `call`, `phase` (`physhow.sim.stepping.Recorder`); `data` carries `task`, `scene`, `fps`."""
    qpos = np.asarray(recorder.qpos, np.float32)
    action = np.asarray(recorder.action, np.float64)
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["task"] = task
        data.attrs["scene"] = scene
        data.attrs["fps"] = recorder.fps
        demo = data.create_group("demo_0")
        demo.attrs["num_samples"] = len(qpos)
        demo.create_dataset("obs/qpos", data=qpos)
        demo.create_dataset("obs/time", data=np.asarray(recorder.times, np.float64))
        demo.create_dataset("obs/vars", data=np.array(recorder.vars, dtype=h5py.string_dtype()))
        demo.create_dataset("action", data=action).attrs["columns"] = np.array(
            world.action_columns, dtype=h5py.string_dtype())
        demo.create_dataset("step", data=np.array([step for step, _, _ in recorder.tags], np.int32))
        demo.create_dataset("call", data=np.array([call for _, call, _ in recorder.tags], dtype=h5py.string_dtype()))
        demo.create_dataset("phase", data=np.array([phase for _, _, phase in recorder.tags],
                                                   dtype=h5py.string_dtype()))


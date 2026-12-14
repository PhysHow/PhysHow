"""Resuming a run from the previous one: each robot command (`physhow.robot.commands`) and the
state it ended in, so that a later run whose commands begin the same restores them in place of
simulating them.  It rests on the simulation being deterministic."""

import pickle


class Resume:
    """Set as `World.resume`, it runs every robot command.  While each command equals the
    previous run's at the same index (`previous`, as `kept` held it), it restores the state that
    command ended in; from the first that differs on, commands run.  `kept` holds this run's
    commands, each with its end state: the world's (`World.saved`), the recorder's frames since
    the command began (`Recorder.saved`) and what the command returned."""

    def __init__(self, world, previous=()):
        self.world = world
        self.previous = list(previous)
        self.kept = []
        self.restored = 0

    def __call__(self, command, run):
        """`run()` for the command `command` (bytes of its name and arguments), or its restored
        result."""
        world, index = self.world, len(self.kept)
        if index < len(self.previous) and self.previous[index][0] == command:
            end = pickle.loads(self.previous[index][1])
            world.restore(end["world"])
            world.recorder.restore(end["recorder"])
            self.kept.append(self.previous[index])
            self.restored += 1
            return end["returned"]
        self.previous = []
        start = len(world.recorder.qpos)
        returned = run()
        end = {"world": world.saved(), "recorder": world.recorder.saved(start), "returned": returned}
        self.kept.append((command, pickle.dumps(end)))
        return returned

    def write(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.kept, f)


def load(path):
    """The commands a run kept (`Resume.write`)."""
    with open(path, "rb") as f:
        return pickle.load(f)

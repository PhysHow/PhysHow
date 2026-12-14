"""The judge J, an online monitor read at the end of every control frame (`Timeline`).

A frame that breaks a rule ends the run as `damaged`.  A frame where the goal has held for
STABLE_SECONDS on end, no rule broken before it, ends the run as `success`, provided no joint
stands past its stops or off its coupling there (`World.check_rest` raises otherwise).  J is
whether the monitor reported success; the run ends at the frame it reports (`Ended`)."""

import json
from pathlib import Path

from physhow import constants
from physhow.sim.state import State
from physhow.sim.stepping import Recorder
from physhow.task.rules import broken, failing, text


class Ended(Exception):
    """The timeline ended the run at the frame just recorded, for `reason`."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class Timeline(Recorder):
    """A recorder that reads every atom each frame (`spans` of frames each holds), keeps the
    first frame each rule broke at (`broken`), the goal literals failing at the last frame
    (`unmet`) and how many frames on end the goal has held (`held`), and ends the run (`ended`)."""

    def __init__(self, world, task):
        super().__init__(world)
        self.task, self.state, self.atoms = task, State(world), task.atoms()
        self.spans, self.broken = {}, {}
        self.unmet, self.held, self.ended = (), 0, None
        self.required = round(constants.STABLE_SECONDS * constants.CONTROL_FREQ)

    def frame(self, qpos=None, time_s=None):
        super().frame(qpos, time_s)
        index = len(self.qpos) - 1
        atom = self.task.truth(self.state)
        for one in self.atoms:
            if not atom(one):
                continue
            spans = self.spans.setdefault(text(one), [])
            if spans and spans[-1][1] == index - 1:
                spans[-1][1] = index
            else:
                spans.append([index, index])
        for rule in broken(self.task.rules, atom):
            self.broken.setdefault(rule, index)
        self.unmet = tuple(failing(self.task.goal, atom))
        self.held = 0 if self.unmet else self.held + 1
        if self.broken:
            self.end("damaged")
        if self.held >= self.required:
            self.world.check_rest("judge")
            self.end("success")

    def end(self, reason):
        self.ended = reason
        raise Ended(reason)

    def saved(self, start):
        return {**super().saved(start), "rules": (self.spans, self.broken, self.unmet, self.held)}

    def restore(self, saved):
        super().restore(saved)
        self.spans, self.broken, self.unmet, self.held = saved["rules"]

    def write(self, path):
        """`timeline.json`: each atom's `[first, last]` frame spans and each broken rule's frame."""
        data = {"frames": len(self.qpos), "fps": self.fps,
                "atoms": dict(sorted(self.spans.items())), "broken": self.broken}
        Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")

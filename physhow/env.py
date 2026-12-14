"""An environment directory `envs/<name>/`: its task, predicates, physics, scene and solution."""

import copy
import json
import os
from pathlib import Path
from types import ModuleType

import numpy as np

from physhow import constants
from physhow.checks import v2
from physhow.sim.world import World, instance
from physhow.task import Task


def load_module(path):
    """The Python file `path` executed as a fresh module, writing no bytecode."""
    path = Path(path)
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


class Env:
    """`task.pddl` bound to `predicates.py`, `physics.py` (or None), the `scene.json` path, `draw`
    of `scene.py`, `solution()` loading `solution.py`, and the `results/` directory.

    `draw(rng, scene)` takes a `np.random.Generator` and a copy of `scene.json` and returns one
    scene of the environment's distribution in the same form (objects `on` others or in the world)."""

    def __init__(self, path):
        self.dir = Path(path).resolve()
        self.name = self.dir.name
        self.predicates = load_module(self.dir / "predicates.py")
        self.task = Task.load(self.dir / "task.pddl", self.predicates)
        physics = self.dir / "physics.py"
        self.physics = load_module(physics) if physics.is_file() else None
        self.scene = self.dir / "scene.json"
        self.draw = load_module(self.dir / "scene.py").draw
        self.results = self.dir / "results"

    def solution(self):
        return load_module(self.dir / "solution.py")

    def check(self, scene, deadline):
        """Build and settle a scene instance, returning the world and its V2 report."""
        world = World(scene, self.physics, deadline=deadline, root=self.dir)
        return world, v2(world)

    def open(self, seed, deadline=float("inf")):
        """Draw the first valid instance for a seed, or return the last failed draw."""
        declared = json.loads(self.scene.read_text())
        rng = np.random.default_rng(seed)
        for draw in range(constants.SCENE_DRAWS):
            state = rng.bit_generator.state
            scene = instance(self.draw(rng, copy.deepcopy(declared)))
            varied = rng.bit_generator.state != state
            world, report = self.check(scene, deadline)
            if report["ok"] or not varied:
                break
        return world, report


def write_scene(world, path):
    """Write the world's scene instance (`World.config`) to `path`, model paths relative to it."""
    config = copy.deepcopy(world.config)
    for entry in config["objects"]:
        entry["model"] = os.path.relpath(world.root / entry["model"], Path(path).parent)
    Path(path).write_text(json.dumps(config, indent=1) + "\n")

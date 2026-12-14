"""Simulation: scene objects and the robot in one MuJoCo model, and the loop that steps them.

    world       World: a scene instance built into a model and its data
    stepping    control frames, physics steps and their checks, waiting for stillness, Recorder
    state       State (read-only readings) and Forces (the physics extension's write port)
    physics     simulation options, constraint hardness, joint stops and couplings
    objects     one scene object built from its asset's `model.json`
    stillness   the stillness window
    cameras     the cameras a run is filmed from, for any simulator
    render      offscreen rendering with MuJoCo
"""

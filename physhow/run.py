"""Run and judge a reference solution on seeds 0–4 or a single seed.

A full run replaces results/ and reports V2–V4 in results/checks.json.
Optional V1 asset diagnostics do not affect validity.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import copy
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
import traceback

import mujoco
import numpy as np
from PIL import Image

from physhow import constants
from physhow.checks import stop_sensitivity, v3
from physhow.env import Env, write_scene
from physhow.io.episode import write_episode
from physhow.io.video import write_film
from physhow.sim.render import Renderer
from physhow.sim.resume import Resume, load
from physhow.sim.state import State
from physhow.judge import Ended, Timeline
from physhow.task.rules import atoms, text


# What a failed V2 stage says of the scene.
REFUSED = {"overlap": "objects overlap where the scene puts them",
           "support": "a fixed object stands on nothing fixed",
           "initialize": "the scene does not settle as placed"}


def _refused(scene):
    """The stop recorded when V2 fails."""
    return {"stage": "scene", "error": REFUSED[scene["stage"]], "said": scene["said"]}


def due(seconds):
    """The wall-clock deadline of `seconds` from now; no limit when None."""
    return float("inf") if seconds is None else time.monotonic() + seconds


def held(env, scene, skips, seconds):
    """V3 (`physhow.checks.v3`) on the instance `scene` against the demonstration's frames, `skips`
    one per frame."""
    world, scene = env.check(scene, due(seconds))
    if not scene["ok"]:
        return {"ok": False, "error": _refused(scene)["error"]}
    return v3(world, env.task, skips)


def hold(world, timeline):
    """Hold the robot until the monitor ends the run (`Ended`), or the world stands still with the
    goal not holding."""
    while True:
        world.stand_still()
        if not timeline.held:
            return


def plain(value):
    """`value` as JSON keeps it: numbers rounded to 4 places, arrays and tuples as lists."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4)
    return value


def snapshot(out, world):
    """`stop.png` of the world as it stands, if its state is finite."""
    if not np.isfinite(world.data.qpos).all():
        return
    renderer = Renderer(world)
    try:
        Image.fromarray(renderer.render()).save(Path(out) / "stop.png")
    finally:
        renderer.close()


def ends(world, task):
    """The goal atoms that each end of each leading object joint's range flips from the world as it
    stands, with the joint and its coupled joints set there and positions recomputed (no stepping)."""
    state, goal = State(world), sorted(atoms(task.goal), key=text)
    now = dict(zip(goal, map(task.truth(state), goal)))
    found, standing = [], world.data
    for name, obj in world.objects.items():
        for joint, info in obj.joint_info.items():
            if info.get("mimic") or info.get("range") is None:
                continue
            for end, value in zip(("low", "high"), info["range"]):
                world.data = copy.copy(standing)
                obj.set_joint_values(world.data.qpos, joint, value)
                mujoco.mj_forward(world.model, world.data)
                atom = task.truth(state)
                flips = {text(one): atom(one) for one in goal if atom(one) != now[one]}
                if flips:
                    found.append({"joint": f"{name}/{joint}", "end": end, "value": value, "atoms": flips})
                    print(f"ends: {name}/{joint} at {end} {value:g}:",
                          ", ".join(f"{one} -> {held}" for one, held in flips.items()), flush=True)
    world.data = standing
    if not found:
        print("ends: no joint end flips a goal atom", flush=True)
    return found


def solve(env, out, seed, seconds, video=True, previous=None):
    """Judge a reference solution, then repeat the scene with the robot stationary for V3."""
    try:
        world, scene = env.open(seed, due(seconds))
        write_scene(world, out / "scene.json")
    except Exception as error:
        traceback.print_exc()
        stop = {"success": False, "stage": "scene", "error": f"{type(error).__name__}: {error}"}
        return stop, {"v2": {"ok": False, "error": stop["error"]}, "v3": None, "v4": {"ok": False}}
    if not scene["ok"]:
        print(f"failed at {scene['stage']}:", "; ".join(scene["said"]), flush=True)
        return {"success": False, **_refused(scene)}, {"v2": scene, "v3": None, "v4": {"ok": False}}
    initial_sensitivity = stop_sensitivity(world, env.task)
    timeline = world.recorder = Timeline(world, env.task)
    timeline.phase = "start"
    if previous is not None:
        world.resume = Resume(world, previous)
    stop = None
    try:
        timeline.frame()
        env.solution().solve(world.robot, State(world))
    except Ended:
        pass
    except Exception as error:
        traceback.print_exc()
        stop = {"stage": "solution", "error": f"{type(error).__name__}: {error}"}
    if world.resume is not None:
        world.resume.write(out / "resume.pkl")
        print(f"restored {world.resume.restored} of {len(world.resume.kept)} commands", flush=True)
    if stop is None and timeline.ended is None:
        try:
            hold(world, timeline)
        except Ended:
            pass
        except Exception as error:
            traceback.print_exc()
            stop = {"stage": "judge", "error": f"{type(error).__name__}: {error}"}
    skips = [action[-1] for action in timeline.action[1:]]
    result = {"frames": len(skips), "unmet": list(timeline.unmet),
              "broken": [{"rule": rule, "frame": frame} for rule, frame in timeline.broken.items()]}
    if stop is None and timeline.ended != "success":
        stop = {"stage": "judge", "error": "a rule is broken" if timeline.broken else "the goal does not hold"}
    result["success"] = stop is None
    if stop is not None:
        result.update(stop)
    # Outputs are written regardless of the remaining budget.
    world.deadline = float("inf")
    timeline.write(out / "timeline.json")
    write_episode(out / "episode.hdf5", timeline, world, env.task.name, str(out / "scene.json"))
    if not result["success"]:
        snapshot(out, world)
    elif video:
        write_film(out, world, timeline)
    print("passed" if result["success"] else f"failed at {result['stage']}: {result['error']}", flush=True)
    found = ends(world, env.task) if np.isfinite(world.data.qpos).all() else None
    sensitivity = {"start": initial_sensitivity,
                   "end": stop_sensitivity(world, env.task) if found is not None else None}
    still = held(env, world.config, skips, seconds)
    said = still.get("error") or f"the goal holds at frame {still['first']}"
    print(f"V3 passed, stopped at frame {still['frames']}" if still["ok"] else f"V3 failed: {said}", flush=True)
    return result, {"v2": scene, "v3": still, "v4": {"ok": result["success"]}, "ends": found, "stop_sensitivity": sensitivity}


class Tee:
    """Writes to every stream it holds."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def reference_env(path):
    """Load the task and check its inputs before replacing any results."""
    env = Env(path)
    for source in (env.scene, env.dir / "solution.py"):
        if not source.is_file():
            raise FileNotFoundError(source)
    return env


def seeded(path, seed, seconds, video=True, resume=False, echo=True):
    """Write one seed's results and return its checks and a short log message."""
    env = reference_env(path)
    out = env.results / str(seed)
    previous = None
    if resume:
        cache = out / "resume.pkl"
        previous = load(cache) if cache.is_file() else ()
    (env.results / "checks.json").unlink(missing_ok=True)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with (out / "log.txt").open("w") as log, \
            redirect_stdout(Tee(sys.stdout, log) if echo else log), \
            redirect_stderr(Tee(sys.stderr, log) if echo else log):
        result, checks = solve(env, out, seed, seconds, video, previous)
        result["valid"] = all(checks[name] is not None and checks[name]["ok"] for name in ("v2", "v3", "v4"))
        (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
        checks["valid"] = result["valid"]
        print("valid" if result["valid"] else "not valid", flush=True)
    (out / "checks.json").write_text(json.dumps(plain(checks), indent=1, ensure_ascii=False) + "\n")
    said = "solution passed" if result["success"] else f"failed at {result['stage']}: {result['error']}"
    return {name: checks[name] for name in ("v2", "v3", "v4", "valid")}, said


def execute(path, seconds, video=True, resume=False, assets=False):
    """Run all seeds in separate processes and report whether all passed V2–V4."""
    if assets:
        from generation.asset_check import measure_assets

    results = reference_env(path).results
    seeds = [str(seed) for seed in range(constants.SEEDS)]
    if results.exists():
        for stale in results.iterdir():
            if resume and stale.name in seeds:
                continue
            if stale.is_dir():
                shutil.rmtree(stale)
            else:
                stale.unlink()
    results.mkdir(exist_ok=True)
    with ProcessPoolExecutor(len(seeds), mp_context=multiprocessing.get_context("spawn")) as pool, \
            (results / "log.txt").open("w") as log, redirect_stdout(Tee(sys.stdout, log)), \
            redirect_stderr(Tee(sys.stderr, log)):
        runs = {seed: pool.submit(seeded, path, int(seed), seconds, video, resume, False) for seed in seeds}
        checks = {"seeds": {}}
        if assets:
            checks["v1"] = measure_assets(Path(path).resolve())
        for seed, run in runs.items():
            try:
                found, said = run.result()
            except Exception as error:
                traceback.print_exc()
                found = {"v2": None, "v3": None, "v4": {"ok": False}, "valid": False}
                said = f"failed: {type(error).__name__}: {error}"
            print(f"seed {seed}: {said}, {'valid' if found['valid'] else 'invalid'}", flush=True)
            checks["seeds"][seed] = found
        checks["passed"] = sum(found["valid"] for found in checks["seeds"].values())
        checks["valid"] = checks["passed"] == len(seeds)
        print(f"{checks['passed']} of {len(seeds)} seeds valid", flush=True)
    (results / "checks.json").write_text(json.dumps(plain(checks), indent=1, ensure_ascii=False) + "\n")
    return checks["valid"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("env", help="environment directory envs/<name>")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--v1", action="store_true", help="include asset diagnostics (requires the generation extra)")
    mode.add_argument("--seed", type=int, default=None, help="run this seed alone (development runs)")
    parser.add_argument("--seconds", type=float, default=None, help="wall-clock limit of the run and of V3 each (development runs)")
    parser.add_argument("--no-video", action="store_false", dest="video", help="skip the video of a passed run")
    parser.add_argument("--resume", action="store_true",
                        help="cache and reuse matching commands while editing only solution.py")
    args = parser.parse_args()
    if args.seed is not None:
        checks, _ = seeded(args.env, args.seed, args.seconds, args.video, args.resume)
        return checks["valid"]
    return execute(args.env, args.seconds, args.video, args.resume, args.v1)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

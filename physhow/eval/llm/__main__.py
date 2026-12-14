"""Evaluate LLM policies on one environment.

    python -m physhow.eval.llm OUT --env PhysHow-Studio/envs/037 --models "$MODEL" --episodes 5 --jobs 5

Container backend, image and credentials come from `physhow/eval/llm/runtime.toml` (or `--runtime PATH`).
Each episode is one `agent.run` into `OUT/<model>/<index>/` on seed `<index>` of the scene, `--jobs`
at a time.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from physhow.env import Env
from physhow.eval.llm import agent, load_runtime, tools

BUDGET = {"calls": 150, "sim_seconds": 600.0}
WALL_SECONDS = 5400


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="directory the episodes are written into")
    parser.add_argument("--env", required=True, type=Path, help="environment directory PhysHow-Studio/envs/037")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--effort", default="high")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--runtime", type=Path,
                        help="path to runtime.toml (default: physhow/eval/llm/runtime.toml or runtime.example.toml)")
    args = parser.parse_args()
    config = load_runtime(args.runtime)
    for cli in {agent.backend(model) for model in args.models}:
        try:
            cli.require_auth(config)
        except OSError as error:
            parser.error(str(error))
    env = Env(args.env)
    out = args.out.resolve()
    pending = []
    for index in range(args.episodes):
        for model in args.models:
            directory = out / model / str(index)
            directory.mkdir(parents=True)
            spec = {"env": str(env.dir), "seed": index, "policy": model, "interface": tools.NAME,
                    "instruction": env.task.instruction, "effort": args.effort, "budget": BUDGET,
                    "wall_seconds": WALL_SECONDS}
            (directory / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
            pending.append(directory)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda d: agent.run(d, config=config), pending))
    failures = sum(result["reason"] == "infra" for result in results)
    if failures:
        raise SystemExit(f"Infrastructure failures in {failures} of {len(results)} episodes. See {out}")


if __name__ == "__main__":
    main()

"""Run a policy with camera observations. The default policy holds still; it is a wiring demo."""

import argparse
import importlib
import json

import physhow
from physhow import constants


class HoldPolicy:
    def predict(self, obs, *, instruction):
        return {"joint_positions": obs["joint_targets"].copy(),
                "gripper_width": obs["gripper_target"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["037"], help="task IDs, or all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=30, help="step budget; 30 for the wiring demo")
    parser.add_argument("--policy", help="your importable module:Class; no-argument constructor")
    parser.add_argument("--output", help="optional output directory outside the source tree")
    args = parser.parse_args()
    policy_class = HoldPolicy
    if args.policy:
        module, name = args.policy.split(":", 1)
        policy_class = getattr(importlib.import_module(module), name)
    tasks = args.tasks
    if tasks == ["all"]:
        catalog = json.loads((constants.STUDIO / "tasks.json").read_text())
        tasks = [task["id"] for task in catalog["tasks"]]
    successes = episodes = 0
    for task in tasks:
        with physhow.make(task, max_steps=args.steps, output_dir=args.output) as env:
            for seed in args.seeds:
                policy = policy_class()
                obs, info = env.reset(seed=seed)
                while True:
                    action = policy.predict(obs, instruction=info["instruction"])
                    obs, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
                episodes += 1
                successes += info["success"]
                print(json.dumps(info), flush=True)
    print(json.dumps({"episodes": episodes, "successes": successes,
                      "success_rate": successes / episodes}))


if __name__ == "__main__":
    main()

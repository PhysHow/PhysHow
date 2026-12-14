# Python policy API

`physhow.make()` uses the same controller and judge as the LLM evaluator. This example holds the current targets for one control frame.

```python
import physhow

with physhow.make("037", max_steps=18000, sim_seconds=600.0) as env:
    obs, info = env.reset(seed=0)
    action = {
        "joint_positions": obs["joint_targets"].copy(),
        "gripper_width": obs["gripper_target"],
    }
    obs, reward, terminated, truncated, info = env.step(action)
```

Choose an ID from the downloaded catalog. Both `37` and `"037"` work. To use another catalog, pass `studio_dir` or set `PHYSHOW_STUDIO` to the directory containing `tasks.json` and `envs/`.

## Observations

| Field | Type / units | Meaning |
|---|---|---|
| `images["head"]` | `uint8[480, 640, 3]` | Head-camera RGB |
| `images["wrist"]` | `uint8[480, 640, 3]` | Wrist-camera RGB |
| `joint_positions` | `float[11]`, m / rad | Measured robot joints |
| `joint_targets` | `float[11]`, m / rad | Current controller targets |
| `gripper_width` | float, m | Measured jaw opening |
| `gripper_target` | float, m | Commanded jaw opening |
| `hand_force` | `float[3]`, N | External tool force in world axes |

Arrays are copies. The policy sees only robot sensors and the task instruction. `info` contains `instruction`, `task_id`, `seed`, `steps`, `sim_seconds`, `success` and `reason`. The optional `reflex` field describes a collision stop.

## Actions and budgets

Use absolute targets in this order. Base x and y are world coordinates in metres, followed by base yaw in radians, lift in metres and seven arm angles in radians. A jaw width of zero closes the gripper. Read `env.action_spec` after reset for limits and joint names. Invalid actions raise an error before simulation advances.

Each `step` commands one frame at 30 Hz. Interpolate targets in your policy for smooth motion. A collision reflex can add a hold frame. The time budget counts whole frames, including reflex frames, rounded down from `sim_seconds * 30`. The step budget counts policy actions.

The judge checks every frame, including the last allowed frame. Success requires 30 consecutive frames with the goal satisfied and no prior constraint violation. Reward is 1 on success and 0 otherwise.

- `terminated` signals success, damage or a physics error.
- `truncated` signals a step or simulation budget limit.
- Check `info["reason"]` and call `reset` before acting again. A failed scene initialization raises an error during reset.

## Running a model

The [example runner](../examples/policy.py) accepts `--policy module:Class`. It creates a new instance without arguments for each task and seed, then calls `predict(obs, *, instruction)` at each step. Use separate processes for parallel evaluation. Keep each environment on one thread for rendering.

Pass `output_dir` to `physhow.make()` to keep the scene, result, timeline and HDF5 trajectory in a separate directory per episode. Otherwise, reset and close remove temporary files. Camera images are returned in memory.

# Policy evaluation

PhysHow evaluates policies using robot camera observations and proprioception. All adapters share the simulation controller and physical-state judge. The task instruction is read from `task.pddl`; reference solutions and object-state access are not part of the policy observation.

| Interface | Entry point | Policy actions |
|---|---|---|
| Python | `physhow.make(task_id)` | Absolute robot joint targets and jaw width at 30 Hz |
| LLM | `python -m physhow.eval.llm` | MCP tools for observation, motion, gripper control, and waiting |

For a custom Python model, start with the [Python API](../../docs/policy.md) and [minimal example](../../examples/policy.py).

## LLM agents

The agent CLI runs inside a lightweight sandbox container with access only to camera images and scratch space, while the host MCP service runs MuJoCo and keeps scene files and reference solutions private.

### 1. Setup

Install the MCP server dependencies in the [PhysHow conda environment](../../README.md#setup), then build the evaluation image once with Docker (no Blender or GPU is required inside the container):

```bash
conda activate physhow
uv pip install -r pyproject.toml --extra llm
docker build -t physhow-eval physhow/eval/llm
```

On clusters with Apptainer/Singularity, convert the Docker image to SIF and set `backend = "sif"` and `[image].sif` in `physhow/eval/llm/runtime.toml`:

```bash
mkdir -p ~/physhow-work
apptainer build ~/physhow-work/physhow-eval.sif docker-daemon://physhow-eval:latest
```

### 2. Configure

Copy [llm/runtime.example.toml](llm/runtime.example.toml) to `physhow/eval/llm/runtime.toml` (gitignored) and fill in `[auth]` (or pass `--runtime /path/to/runtime.toml`):

```bash
cp physhow/eval/llm/runtime.example.toml physhow/eval/llm/runtime.toml
```

- **Codex**: sign in with `codex login` and set `[auth].codex` to your `auth.json` path (default `~/.codex/auth.json`).
- **Claude Code**: generate a token with `claude setup-token` and set `[auth].claude_oauth_token`.

### 3. Run

Use a fresh output directory outside the repository. Model names beginning with `claude-` use Claude Code; other names use Codex. Both receive the same instructions, tools, and budgets across seeds `0`–`4`. Choose `--jobs` according to available host memory.

```bash
python -m physhow.eval.llm /path/to/evaluations/037 \
    --env PhysHow-Studio/envs/037 --models gpt-6.3-astra \
    --effort high --episodes 5 --jobs 1
```

### Robot MCP tools

| Tool | Action |
|---|---|
| `observe()` | Read robot state and head/wrist RGB images |
| `move(targets, max_force, seconds)` | Straight-line tool/base motion with a force stop |
| `travel(targets, max_force)` | Planned collision-avoiding motion |
| `gripper(width, force)` | Set jaw opening or close with a force limit |
| `wait(seconds)` | Hold still and let simulated time advance |
| `give_up(reason)` | End the episode as incomplete |

Both cameras return 640×480 RGB. Tool positions use world coordinates. Base angles use degrees in MCP and radians in Python. See the [tool definitions](llm/server.py) and [robot prompt](llm/prompt.py).

Each episode allows 150 calls, 600 simulated seconds and 5,400 wall-clock seconds. A tool call can span many control frames. Once the scene settles, `wait` can skip the remaining time without consuming the simulation budget.

## Outcomes and metrics

The judge checks each control frame. Goals must hold continuously for one second, without a preceding constraint violation, to count as success. Constraint violations end the episode immediately. The standard collision reflex stops robot motion when tool force exceeds the configured threshold.

| Reason | Interpretation |
|---|---|
| `success` | Task completed |
| `damaged` | A task constraint was violated |
| `give_up`, `call_budget`, `sim_budget`, `max_steps`, `wall_clock`, `stalled` | Incomplete episode |
| `scene_*` | Initial scene could not be opened for evaluation |
| `physics_error` | Simulation or physical-validity failure |
| `infra` | Server startup, CLI, authentication, quota, or connection failure |

Report the tasks, seeds, interface, budgets and runtime configuration with success rates. Account for every episode and list scene, physics and infrastructure failures separately.

## Outputs

Each LLM episode writes to `<output>/<model>/<episode>/`.

| File | Content |
|---|---|
| `spec.json` | Task, seed, policy, interface, instruction, and budgets |
| `result.json` | Success, termination reason, unmet goals, damage, and usage |
| `scene.json` | Instantiated scene for replay |
| `observations/` | Images shown to the policy |
| `episode.hdf5` | Recorded physical trajectory and robot actions |
| `timeline.json` | Goal and constraint states over time |
| `video.mp4` | Episode replay |

LLM runs also save the prompt, transcript, tool calls, and process diagnostics. The episode server has 60 seconds to start. A video export failure is recorded separately as `video_error` in `agent.json` and leaves the verdict unchanged.

# Environment generation

The [launcher](launch.py) gives a coding agent a written request, optional images, [stage instructions](context/) and [modeling skills](skills/). The agent builds assets with [generation.author](author/), defines the task and checks its solution in MuJoCo.

## Setup

Run all commands below from the repository root in the [PhysHow conda environment](../README.md#setup) (you can skip the PhysHow-Studio download). Requires Linux with an NVIDIA GPU and [Docker](https://docs.docker.com/engine/install/) with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

### 1. Build the container

Build the image once from the repository root. It bundles Blender 5.2, both agent CLIs, and the generation dependencies.

```bash
docker build -t physhow-gen -f generation/Dockerfile .
```

On shared GPU clusters with [Apptainer](https://apptainer.org/docs/admin/main/installation.html) or Singularity, convert the Docker image to SIF and set `backend = "sif"` and `[image].sif` in `generation/runtime.toml`:

```bash
mkdir -p ~/physhow-work
apptainer build ~/physhow-work/physhow-gen.sif docker-daemon://physhow-gen:latest
```

### 2. Configure

Copy [runtime.example.toml](runtime.example.toml) to `generation/runtime.toml` (gitignored) and edit `[agent]`:

```bash
cp generation/runtime.example.toml generation/runtime.toml
```

- **Codex** (default): sign in with `codex login` using [file-based credential storage](https://developers.openai.com/codex/auth/), keep `provider = "codex"`, and set `auth` to your `auth.json` path (default `~/.codex/auth.json`, mounted read-write for token refresh).
- **Claude Code**: generate a token with [`claude setup-token`](https://code.claude.com/docs/en/authentication), then set `provider = "claude"`, `model = "claude-opus-5-5"`, and `oauth_token` under `[agent]`.

## Generate an environment

Outputs go to `<work>/envs/<request>` by default (`--env` overrides the target directory, `--runtime` picks a different TOML file, and `--dry-run` prints the container command without running). Use trusted requests and keep credentials out of Git.

```bash
python -m generation.launch build examples/generation/recliner
```

### Optional: concept images

To generate reference images before a build, run `concept` on a writable copy of the request. It runs Codex in the same container using `[agent].auth` from `generation/runtime.toml`.

```bash
mkdir -p ~/physhow-work/requests
cp -R examples/generation/recliner ~/physhow-work/requests/
python -m generation.launch concept ~/physhow-work/requests/recliner
python -m generation.launch build ~/physhow-work/requests/recliner
```

## Validation

The final run checks all five seeds. Each seed must start in a stable scene (V2), keep the goal unmet with the robot idle (V3), and complete the reference solution without damage (V4). V1 measures visual and collision geometry differences for review. Transcripts are saved under `<work>/runs`.

To revalidate an environment on the host, install the generation extra and run with `--v1` (replaces previous results):

```bash
uv pip install -r pyproject.toml --extra generation
python -m physhow.run ~/physhow-work/envs/recliner --v1
```

Read `results/checks.json` for overall `valid` and each seed's checks. Each check has an `ok` flag. In each seed's `result.json`, `success` describes the demonstration and `valid` covers V2–V4.

## Asset utilities

These commands run inside the `physhow-gen` container during generation (running them directly on the host requires Blender 5.2 and `uv pip install -r pyproject.toml --extra generation`):

| Command | Purpose |
|---|---|
| `python -m generation.build <asset>` | Export a Blender asset program |
| `python -m generation.asset_check <asset>` | Measure visual and collision geometry differences (V1) |
| `python -m generation.inspect <asset>` | Inspect geometry, joint motion and rendered views |
| `python -m generation.render <env> --scene` | Inspect the initial scene after a run |
| `python -m generation.render <env> --stills` | Inspect the first recorded frame |

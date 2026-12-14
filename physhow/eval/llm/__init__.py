"""LLM policies: a model behind Codex or Claude Code drives the robot through MCP tool calls.

    tools      the calls (move, gripper, wait, observe, give_up) and their budgets
    control    what a move, a gripper and a wait command do
    prompt     what the model is told
    server     the episode served as MCP tools
    agent      one episode, the model's CLI in its container (Dockerfile)
    codex      Codex as that CLI
    claude     Claude Code as that CLI
"""

import shutil
import tomllib
from pathlib import Path

from physhow.constants import CODE_ROOT

HERE = Path(__file__).resolve().parent
MCP_STARTUP_SECONDS = 60


def load_runtime(path=None):
    """Load LLM eval runtime config from `path`, else `runtime.toml`, else `runtime.example.toml`."""
    if path is not None:
        source = Path(path)
    elif (HERE / "runtime.toml").is_file():
        source = HERE / "runtime.toml"
    else:
        source = HERE / "runtime.example.toml"
    config = tomllib.loads(source.read_text())
    if config["backend"] not in ("docker", "sif"):
        raise ValueError(f"Unsupported backend {config['backend']!r} in {source}; expected 'docker' or 'sif'")
    return config


def resolve(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (CODE_ROOT / path).resolve()


def executable(backend):
    if backend == "docker":
        return shutil.which("docker") or "docker"
    return shutil.which("apptainer") or shutil.which("singularity") or "apptainer"


def image_ref(config):
    backend = config["backend"]
    value = config["image"][backend]
    return str(resolve(value)) if backend == "sif" else value


def codex_auth(config):
    return resolve(config["auth"]["codex"])

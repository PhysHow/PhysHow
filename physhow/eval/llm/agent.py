"""One LLM episode: the episode served on the host (`server`), the model's CLI driving it from a
container configured in `physhow/eval/llm/runtime.toml` (`Dockerfile`, Docker or Apptainer/Singularity).
Models named `claude-*` run in Claude Code (`claude`), the others in Codex (`codex`).

The container sees the episode's `observations/` read-only at /observations, a scratch directory it
works in at /scratch, and its CLI with the CLI's home.  The model calls the robot's MCP tools
directly; code it runs goes through bash, which has no network (`Dockerfile`), so it cannot drive the
robot.  The CLI stopping early is told to continue at most NUDGES times and is killed past the wall
clock; a failure of the CLI itself ends the episode as `infra`.  Besides the episode's record the
directory keeps `prompt.txt`, `transcript.jsonl`, `agent.err`, `server.log` and `agent.json`.
"""

from contextlib import contextmanager
from http.client import HTTPException
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

from physhow import constants
from physhow.eval.llm import MCP_STARTUP_SECONDS, claude, codex, executable, image_ref, load_runtime, prompt

NUDGES = 2
CONTINUE = ("The episode is not over: the task is not done yet and budget remains. Continue working "
            "on the task with the robot tools until the environment ends the episode.")


def backend(model):
    """The module running `model`: `setup`, `command`, `completed` and `usage`."""
    if model.startswith("claude-"):
        return claude
    return codex


def finish(port, reason):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/finish", data=json.dumps({"reason": reason}).encode(),
                                     headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.loads(reply.read())


def events(path):
    """The JSON events of a CLI's run; a line that is not JSON is kept as `raw`."""
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            event = None
        yield event if isinstance(event, dict) else {"raw": line}


def scrubbed(value):
    """`value` (an event or a part of one) with every picture's data left out; a picture of a robot
    tool's result, which follows its `<camera> camera:` and the state, names its observation file."""
    if isinstance(value, dict):
        if value.get("type") == "image":
            return {"type": "image"}
        return {key: scrubbed(item) for key, item in value.items()}
    if not isinstance(value, list):
        return value
    texts, out = [], []
    for item in value:
        if isinstance(item, dict) and item.get("type") == "text":
            texts.append(item["text"])
        if isinstance(item, dict) and item.get("type") == "image" and texts and texts[-1].endswith(" camera:"):
            observation = json.loads(texts[0])["observation"]
            out.append({"type": "image", "file": f"observations/{observation:03d}_{texts[-1].removesuffix(' camera:')}.png"})
        else:
            out.append(scrubbed(item))
    return out


def container_command(config, mounts, env, secrets, cli_cmd, container_name=None):
    """Build the Docker or Apptainer/Singularity command for one attempt."""
    kind = config["backend"]
    image = image_ref(config)
    if kind == "docker":
        argv = [executable("docker"), "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
                "--network", "host",
                "--security-opt", "seccomp=unconfined",
                "--security-opt", "apparmor=unconfined",
                "-w", "/scratch"]
        if container_name:
            argv += ["--name", container_name]
        for source, target, mode in mounts:
            argv += ["-v", f"{source}:{target}:{mode}"]
        for key, value in env.items():
            argv += ["-e", f"{key}={value}"]
        for key in secrets:
            argv += ["-e", key]
        return [*argv, image, *cli_cmd]

    argv = [executable("sif"), "exec", "--containall", "--cleanenv", "--pwd", "/scratch"]
    for source, target, mode in mounts:
        argv += ["--bind", f"{source}:{target}:{mode}"]
    for key, value in env.items():
        argv += ["--env", f"{key}={value}"]
    return [*argv, image, *cli_cmd]


def container_env(config, secrets):
    environment = dict(os.environ)
    if config["backend"] == "docker":
        environment.update(secrets)
    else:
        for key, value in secrets.items():
            environment[f"APPTAINERENV_{key}"] = value
            environment[f"SINGULARITYENV_{key}"] = value
    return environment


@contextmanager
def episode_server(directory, port_file):
    command = [sys.executable, "-m", "physhow.eval.llm.server", str(directory), "--port-file", str(port_file)]
    with (directory / "server.log").open("w") as log:
        server = subprocess.Popen(command, env={**os.environ, "PYTHONPATH": str(constants.CODE_ROOT)},
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + MCP_STARTUP_SECONDS
        while not port_file.exists():
            if server.poll() is not None:
                raise ChildProcessError(f"Episode server exited with code {server.returncode}, see server.log")
            if time.monotonic() >= deadline:
                raise TimeoutError("Episode server startup timed out")
            time.sleep(0.5)
        yield server, int(port_file.read_text())
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()


def drive(directory, scratch, port, spec, cli, attempts, config):
    """Continue only cleanly completed CLI turns while the episode is still open."""
    work = scratch / "work"
    work.mkdir()
    cli_mounts, env, secrets = cli.setup(scratch, port, spec, config)
    mounts = [(work, "/scratch", "rw"), (directory / "observations", "/observations", "ro"), *cli_mounts]
    environment = container_env(config, secrets)
    message = prompt.system(spec["budget"]) + "\n\n" + prompt.task(spec["instruction"])
    (directory / "prompt.txt").write_text(message)
    deadline = time.monotonic() + spec["wall_seconds"]
    for attempt in range(NUDGES + 1):
        if (directory / "result.json").exists():
            return None
        if time.monotonic() >= deadline:
            return "wall_clock"
        container_name = f"physhow-eval-{uuid.uuid4().hex[:12]}" if config["backend"] == "docker" else None
        command = container_command(
            config, mounts, env, secrets,
            cli.command(spec, attempt, message if attempt == 0 else CONTINUE),
            container_name=container_name,
        )
        stream = scratch / f"events_{attempt}.jsonl"
        timed_out = False
        with stream.open("w") as stdout, (directory / "agent.err").open("a") as stderr:
            print(f"== attempt {attempt}", file=stderr, flush=True)
            process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr, start_new_session=True)
            try:
                code = process.wait(timeout=deadline - time.monotonic())
            except subprocess.TimeoutExpired:
                if container_name:
                    subprocess.run([executable("docker"), "rm", "-f", container_name],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
                timed_out = True
        attempts.append({"attempt": attempt, "exit": code, "ended": time.time()})
        with (directory / "transcript.jsonl").open("a") as out:
            for event in events(stream):
                out.write(json.dumps({"attempt": attempt, **scrubbed(event)}) + "\n")
        if timed_out:
            return "wall_clock"
        if code or not cli.completed(events(stream)):
            return "infra"
    return "stalled"


def run(directory, *, config=None):
    """The episode server owns the verdict. Report execution errors separately."""
    directory = Path(directory)
    config = config if config is not None else load_runtime()
    spec = json.loads((directory / "spec.json").read_text())
    cli = backend(spec["policy"])
    transcript = directory / "transcript.jsonl"
    result_path = directory / "result.json"
    record = {"started": time.time(), "backend": config["backend"],
              "image": image_ref(config), "attempts": []}
    try:
        with tempfile.TemporaryDirectory(prefix="physhow-episode-") as scratch, \
                episode_server(directory, Path(scratch) / "port") as (server, port):
            try:
                reason = drive(directory, Path(scratch), port, spec, cli, record["attempts"], config)
            except OSError as error:
                record["cli_error"] = str(error)
                reason = "infra"
            result = finish(port, reason)
            try:
                code = server.wait(timeout=3600)
                if code:
                    record["video_error"] = f"Episode server exited with code {code}, see server.log"
            except subprocess.TimeoutExpired:
                record["video_error"] = "Episode video timed out"
    except (OSError, HTTPException) as error:
        record["server_error"] = str(error)
        if result_path.exists():
            result = json.loads(result_path.read_text())
        else:
            result = {"env": spec["env"], "success": False, "reason": "infra", "note": str(error)}
            result_path.write_text(json.dumps(result, indent=2) + "\n")
    record.update(ended=time.time(), usage=cli.usage(events(transcript)) if transcript.exists() else {})
    (directory / "agent.json").write_text(json.dumps(record, indent=2) + "\n")
    return result

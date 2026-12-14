"""Start one agent session for a request and keep its transcript and usage.

    python -m generation.launch [--runtime PATH] concept <request dir> [--dry-run]
    python -m generation.launch [--runtime PATH] build <request dir> [--env <env dir>] [--dry-run]

All runtime settings (container backend, image, workspace, agent, model, effort, time budget and
credentials) come from `generation/runtime.toml` (falling back to `generation/runtime.example.toml`,
or `--runtime PATH`).

`concept` runs `codex exec` in the generation container with `context/CONCEPT.md` (`{{request}}`
filled in) and any photos in `<request>/images/` attached; the generated PNGs and README.md replace
`<request>/concept/`.

`build` runs `claude -p` or `codex exec` in the generation container. The pages of
`generation/context/` are rendered with `{{paths.*}}`, `{{time_limit}}` and `{{deadline}}` and
mounted read-only at `/work/context`. `generation/skills/` is mounted read-only as the agent's
skills, with `ASSET_SKILLS` preloaded into `asset-builder`.
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
CONTEXT_DIR = HERE / "context"
SKILLS_DIR = HERE / "skills"

PLACEHOLDER = re.compile(r"{{\s*([a-z_.]+)\s*}}")
# Words of a result event that ended on a server or network failure rather than on the agent.
TRANSIENT = ("overloaded", "api error: 5", "connection error", "network", "econnreset", "etimedout", "socket hang up")
RESUME = "Your session was cut off by a server error. Continue the job where you left off."
# Where each agent CLI discovers project skills in WORKDIR (/work), outside the mounted home.
SKILLS = {"claude": "/work/.claude/skills", "codex": "/work/.agents/skills"}
SETTINGS = {"disableBundledSkills": True, "skillOverrides": {"design": "off", "doctor": "off"},
            "enabledPlugins": {"cc-plugin-plugin-authoring@builtin": False},
            "env": {"BASH_MAX_TIMEOUT_MS": "3600000"}}
PAGES = ("BUILD", "ASSET", "ENV", "QUALITY", "REVIEW")
# The skills loaded into an asset-builder's context when it starts.
ASSET_SKILLS = ("dimensions", "parts-and-joints", "blender-forms", "materials", "inspecting-assets", "simulation-pitfalls")
REVIEWER = "Reads the environment and reports the problems that matter most for the task."
BUILDER = "Builds and checks one asset program from a plan row and its reference sheet."
CODEX = "codex"
# Every tool Codex offers besides the shell, viewing images, skills and subagents, off; Codex's own bundled skills
# off; its command sandbox off, the container is the sandbox.
CODEX_OFF = ("apps", "plugins", "browser_use", "browser_use_external", "computer_use", "image_generation", "sleep_tool",
             "goals", "tool_suggest", "in_app_browser", "shell_snapshot", "hooks", "remote_plugin",
             "skill_mcp_dependency_install", "workspace_dependencies")
# Subagents running at once: an asset-builder for every asset of a plan.
CODEX_THREADS = 10
# Codex hands a subagent the whole conversation unless told otherwise; Claude Code starts one with its own prompt only.
CODEX_SPAWN = ("\n\nWhen you spawn an asset-builder or a reviewer, pass fork_turns=\"none\": it starts from its own "
               "instructions and the message you send it, which names everything it needs.")
CODEX_CONFIG = """model = {model}
model_reasoning_effort = {effort}
approval_policy = "never"
sandbox_mode = "danger-full-access"

[features]
{features}

[skills.bundled]
enabled = false

[agents]
max_concurrent_threads_per_session = {threads}
"""
CONCEPT_CODEX_CONFIG = """model = {model}
model_reasoning_effort = {effort}
approval_policy = "never"
sandbox_mode = "danger-full-access"
"""
CONCEPT_MODEL = "gpt-6.3-astra"


def load_runtime(path=None):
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
    return resolve(config["agent"].get("auth", "~/.codex/auth.json"))


def render(path, values):
    """The text of `path` with each `{{a.b}}` replaced by values["a"]["b"]."""
    def value(match):
        found = values
        for key in match.group(1).split("."):
            found = found[key]
        return str(found)
    return PLACEHOLDER.sub(value, path.read_text())


def binds(request, env_override, work, home, provider):
    """The job's name and its binds {placeholder: (host path, container path, mode)}."""
    request = request.resolve()
    envs = work / "envs"
    env = (env_override or envs / request.name).resolve()
    return request.name, {"code": (CODE_ROOT, "/opt/physhow", "ro"),
                          "context": (Path(home) / "context", "/work/context", "ro"),
                          "envs": (envs, "/work/envs", "ro"),
                          "request": (request, "/work/request", "ro"),
                          "env": (env, "/work/env", "rw"),
                          "skills": (SKILLS_DIR, SKILLS[provider], "ro")}


def pages(minutes, mounts):
    """Render the job's pages into the bound context directory; their texts by name."""
    values = {"paths": {key: target for key, (_, target, _) in mounts.items()}, "time_limit": minutes,
              "deadline": time.strftime("%H:%M UTC", time.gmtime(time.time() + 60 * minutes))}
    context = mounts["context"][0]
    context.mkdir()
    for page in PAGES:
        (context / f"{page}.md").write_text(render(CONTEXT_DIR / f"{page}.md", values))
    return {page: (context / f"{page}.md").read_text() for page in PAGES}


def container(config, mounts, home, *, extra_mounts=(), env=None, secrets=(), gpu=True, workdir="/work"):
    """Container command prefix for Docker or Apptainer/Singularity."""
    backend = config["backend"]
    all_mounts = [*mounts, *extra_mounts]
    env = env or {}
    if backend == "docker":
        argv = [executable("docker"), "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}"]
        if gpu:
            selection = os.environ.get("CUDA_VISIBLE_DEVICES")
            if selection:
                gpus = f'"device={selection}"' if "," in selection else f"device={selection}"
            else:
                gpus = "all"
            argv += ["--gpus", gpus,
                     "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility"]
        argv += ["-w", workdir, "-e", "HOME=/home/agent",
                 "-v", f"{home}/home:/home/agent", "-v", f"{home}/tmp:/tmp"]
        for source, target, mode in all_mounts:
            argv += ["-v", f"{source}:{target}:{mode}"]
        for key, value in env.items():
            argv += ["-e", f"{key}={value}"]
        for key in secrets:
            argv += ["-e", key]
        return [*argv, image_ref(config)]

    argv = [executable("sif"), "exec", "--containall", "--cleanenv"]
    if gpu:
        argv.append("--nv")
        selection = os.environ.get("CUDA_VISIBLE_DEVICES")
        if selection:
            argv += ["--env", f"CUDA_VISIBLE_DEVICES={selection}"]
    argv += ["--home", f"{home}/home:/home/agent", "--pwd", workdir, "-B", f"{home}/tmp:/tmp"]
    for source, target, mode in all_mounts:
        argv += ["-B", f"{source}:{target}:{mode}"]
    for key, value in env.items():
        argv += ["--env", f"{key}={value}"]
    return [*argv, image_ref(config)]


def container_env(config, tmp, secrets=None):
    """Host environment for launching the container, passing secrets without exposing them on argv."""
    environment = dict(os.environ)
    secrets = secrets or {}
    if config["backend"] == "docker":
        environment.update(secrets)
    else:
        environment["APPTAINER_TMPDIR"] = str(tmp)
        environment["SINGULARITY_TMPDIR"] = str(tmp)
        for key, value in secrets.items():
            environment[f"APPTAINERENV_{key}"] = value
            environment[f"SINGULARITYENV_{key}"] = value
    return environment


def claude(config, mounts, home):
    """Render the job's pages; the container command line running `claude -p`."""
    agent = config["agent"]
    text = pages(agent["minutes"], mounts)
    reviewer = {"description": REVIEWER, "prompt": text["REVIEW"],
                "tools": ["Read", "Glob", "Grep", "Bash"], "model": "inherit"}
    builder = {"description": BUILDER, "prompt": text["ASSET"],
               "tools": ["Read", "Write", "Edit", "Bash", "Glob", "Grep"], "skills": list(ASSET_SKILLS),
               "model": "inherit"}
    return [*container(config, mounts.values(), home, secrets=("CLAUDE_CODE_OAUTH_TOKEN",)),
            "claude", "-p", text["BUILD"], "--output-format", "stream-json",
            "--verbose", "--permission-mode", "bypassPermissions", "--settings", json.dumps(SETTINGS),
            "--agents", json.dumps({"asset-builder": builder, "reviewer": reviewer}),
            "--model", agent["model"], "--effort", agent["effort"]]


def string(text):
    """`text` as a TOML string."""
    return json.dumps(text, ensure_ascii=False)


def agent_toml(name, description, instructions):
    return (f"name = {string(name)}\ndescription = {string(description)}\n"
            f"developer_instructions = {string(instructions)}\n")


def codex(config, mounts, home):
    """Render the job's pages and write the job's Codex home; the container command line running `codex exec`."""
    agent = config["agent"]
    text = pages(agent["minutes"], mounts)
    skills_target = mounts["skills"][1]
    loaded = "".join(f"\n\n<skill>\n<name>{name}</name>\n<path>{skills_target}/{name}/SKILL.md</path>\n"
                     f"{(SKILLS_DIR / name / 'SKILL.md').read_text()}</skill>" for name in ASSET_SKILLS)
    directory = Path(home) / "codex"
    (directory / "agents").mkdir(parents=True)
    (directory / "config.toml").write_text(CODEX_CONFIG.format(
        model=string(agent["model"]), effort=string(agent["effort"]),
        features="\n".join(f"{name} = false" for name in CODEX_OFF), threads=CODEX_THREADS))
    (directory / "agents" / "asset-builder.toml").write_text(agent_toml("asset-builder", BUILDER, text["ASSET"] + loaded))
    (directory / "agents" / "reviewer.toml").write_text(agent_toml("reviewer", REVIEWER, text["REVIEW"]))
    (directory / "auth.json").touch()
    extra = [(directory, "/codex", "rw"),
             (codex_auth(config), "/codex/auth.json", "rw")]
    return [*container(config, mounts.values(), home, extra_mounts=extra, env={"CODEX_HOME": "/codex"}),
            CODEX, "exec", "--json", "--skip-git-repo-check", "--", text["BUILD"] + CODEX_SPAWN]


def last_result(transcript):
    """The last `result` event of the transcript, or None."""
    found = None
    for line in transcript.read_text().splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            found = event
    return found


def transient(result):
    return bool(result and result.get("is_error")) and any(word in str(result.get("result", "")).lower()
                                                           for word in TRANSIENT)


def follow_claude(argv, transcript, environment):
    """Run `claude -p`, once more resuming its session when it ended on a server or network failure."""
    code = run(argv, transcript, environment)
    result = last_result(transcript)
    resumed = transient(result) and bool(result.get("session_id"))
    if resumed:
        prompt = argv.index("-p") + 1
        code = run([*argv[:prompt], RESUME, "--resume", result["session_id"], *argv[prompt + 1:]],
                   transcript, environment)
        result = last_result(transcript)
    result = result or {}
    return {"exit": code, "resumed": resumed, "session": result.get("session_id"), "is_error": result.get("is_error"),
            "cost_usd": result.get("total_cost_usd"), "usage": result.get("usage"), "turns": result.get("num_turns"),
            "duration_ms": result.get("duration_ms")}


def turns(transcript):
    """The events of a `codex exec --json` transcript; whether its last turn failed."""
    events = []
    for line in transcript.read_text().splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    ends = [event["type"] for event in events if event.get("type") in ("turn.completed", "turn.failed")]
    return events, ends[-1:] != ["turn.completed"]


def follow_codex(argv, transcript, environment, home):
    """Run `codex exec`, once more resuming its session when its turn failed. Copies Codex sessions next to transcript."""
    code = run(argv, transcript, environment)
    events, resumed = turns(transcript)
    session = next((event["thread_id"] for event in events if event["type"] == "thread.started"), None)
    if resumed and session:
        start = argv.index(CODEX) + 2
        code = run([*argv[:start], "resume", "--json", "--skip-git-repo-check", session, RESUME], transcript,
                   environment)
    events, failed = turns(transcript)
    sessions = Path(home) / "codex" / "sessions"
    if sessions.is_dir():
        shutil.copytree(sessions, transcript.parent / "sessions")
    return {"exit": code, "resumed": resumed, "session": session, "is_error": failed,
            "usage": [event["usage"] for event in events if event["type"] == "turn.completed"]}


def run(argv, transcript, environment):
    with transcript.open("a") as out:
        return subprocess.run(argv, stdout=out, stdin=subprocess.DEVNULL, env=environment).returncode


def require_codex_auth(config):
    auth = codex_auth(config)
    if not auth.is_file():
        raise FileNotFoundError(f"Codex auth.json not found at {auth}; sign in with `codex login` or set [agent].auth")
    return auth


def concept(args, config, work):
    """Draw the request's reference images with one `codex exec` in the container and put them in <request>/concept/."""
    request = args.request.resolve()
    agent = config["agent"]
    model = agent["model"] if agent["provider"] == "codex" else CONCEPT_MODEL
    effort = agent["effort"]
    tmp = work / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    directory = work / "runs" / "concept" / request.name / time.strftime("%Y%m%d-%H%M%S")
    prompt = render(CONTEXT_DIR / "CONCEPT.md", {"request": (request / "request.md").read_text()})
    images_dir = request / "images"
    image_files = sorted(p for p in images_dir.glob("*") if p.is_file()) if images_dir.is_dir() else []
    images = [item for path in image_files for item in ("-i", f"/work/images/{path.name}")]

    with tempfile.TemporaryDirectory(prefix="physhow-concept-", dir=tmp) as home:
        codex_dir = Path(home) / "codex"
        codex_dir.mkdir()
        (codex_dir / "config.toml").write_text(CONCEPT_CODEX_CONFIG.format(
            model=string(model), effort=string(effort)))
        (codex_dir / "auth.json").touch()
        mounts = [(directory, "/work/run", "rw"),
                  (codex_dir, "/codex", "rw"),
                  (codex_auth(config), "/codex/auth.json", "rw")]
        if images_dir.is_dir():
            mounts.append((images_dir, "/work/images", "ro"))
        argv = [*container(config, mounts, home, env={"CODEX_HOME": "/codex"}, gpu=False, workdir="/work/run"),
                CODEX, "exec", "--json", "--skip-git-repo-check", "-C", "/work/run", *images, "--", prompt]
        if args.dry_run:
            print(shlex.join(argv))
            return 0
        require_codex_auth(config)
        for sub in ("home", "tmp"):
            os.mkdir(f"{home}/{sub}")
        directory.mkdir(parents=True)
        record = {"kind": "concept", "name": request.name, "backend": config["backend"], "model": model,
                  "effort": effort, "command": argv, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        transcript = directory / "transcript.jsonl"
        code = run(argv, transcript, container_env(config, tmp))
        events, failed = turns(transcript)
        sessions = codex_dir / "sessions"
        if sessions.is_dir():
            shutil.copytree(sessions, directory / "sessions")

    record.update(ended=time.strftime("%Y-%m-%dT%H:%M:%S"), exit=code,
                  session=next((e["thread_id"] for e in events if e["type"] == "thread.started"), None),
                  usage=[e["usage"] for e in events if e["type"] == "turn.completed"])
    (directory / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(directory)
    if code or failed:
        return code or 1

    drawings = list(directory.glob("*.png"))
    if directory / "scene.png" not in drawings or len(drawings) < 2:
        raise RuntimeError("Expected scene.png and at least one object sheet")

    target = request / "concept"
    outputs = [directory / "README.md", *drawings]
    for path in outputs:
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Missing or empty concept file: {path.name}")
    with tempfile.TemporaryDirectory(dir=request) as staging:
        for path in outputs:
            shutil.move(path, staging)
        if target.exists():
            shutil.rmtree(target)
        Path(staging).rename(target)
    return 0


def main():
    parser = argparse.ArgumentParser(prog="python -m generation.launch")
    parser.add_argument("--runtime", type=Path,
                        help="Path to runtime.toml (default: generation/runtime.toml or generation/runtime.example.toml)")
    jobs = parser.add_subparsers(dest="kind", required=True)
    draw = jobs.add_parser("concept", help="draw reference images into <request>/concept/ with codex")
    draw.add_argument("request", type=Path)
    draw.add_argument("--dry-run", action="store_true", help="print the container command and exit")
    build = jobs.add_parser("build", help="build <work>/envs/<name>/ from a request")
    build.add_argument("request", type=Path)
    build.add_argument("--env", type=Path, help="environment directory (default: <work>/envs/<request name>)")
    build.add_argument("--dry-run", action="store_true", help="print the container command and exit")
    args = parser.parse_args()

    config = load_runtime(args.runtime)
    work = resolve(config["work"])
    if not (args.request.resolve() / "request.md").is_file():
        raise FileNotFoundError(f"request.md not found in {args.request.resolve()}")
    if args.kind == "concept":
        return concept(args, config, work)

    agent = config["agent"]
    provider = agent["provider"]
    if provider not in ("claude", "codex"):
        raise ValueError(f"Unsupported [agent].provider {provider!r}; expected 'codex' or 'claude'")

    tmp = work / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="physhow-agent-", dir=tmp) as home:
        name, mounts = binds(args.request, args.env, work, home, provider)
        argv = (claude if provider == "claude" else codex)(config, mounts, home)
        if args.dry_run:
            print(shlex.join(argv))
            return 0
        if provider == "claude":
            token = agent.get("oauth_token", "")
            if not token:
                raise PermissionError("Set [agent].oauth_token in runtime.toml to run Claude Code")
            secrets = {"CLAUDE_CODE_OAUTH_TOKEN": token}
        else:
            require_codex_auth(config)
            secrets = {}
        for sub in ("home", "tmp"):
            os.mkdir(f"{home}/{sub}")
        (work / "envs").mkdir(parents=True, exist_ok=True)
        for source, _, mode in mounts.values():
            if mode == "rw":
                source.mkdir(parents=True, exist_ok=True)
        directory = work / "runs" / args.kind / name / time.strftime("%Y%m%d-%H%M%S")
        directory.mkdir(parents=True, exist_ok=True)
        environment = container_env(config, tmp, secrets)
        record = {"kind": args.kind, "name": name, "backend": config["backend"], "agent": provider,
                  "command": argv, "model": agent["model"], "effort": agent["effort"],
                  "minutes": agent["minutes"], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if provider == "claude":
            record.update(follow_claude(argv, directory / "transcript.jsonl", environment))
        else:
            record.update(follow_codex(argv, directory / "transcript.jsonl", environment, home))
    record["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (directory / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(directory)
    return record["exit"]


if __name__ == "__main__":
    raise SystemExit(main())

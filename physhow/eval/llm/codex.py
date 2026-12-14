"""Codex as an LLM agent's CLI (`agent`): its home, command line, failures and usage.

The model's own tool mode stays as its catalogue sets it, with the robot's MCP namespace taken out of
`exec` so its tools are called directly, one tool call each.  Sub-agents get no thread to run on, and
every other tool Codex offers is off.  Codex's own command sandbox needs mounts the container does not
allow; the container is the sandbox instead.  Each episode receives its own copy of `auth.json` in
scratch so concurrent jobs do not overwrite each other.
"""

import shutil

from physhow.eval.llm import MCP_STARTUP_SECONDS, codex_auth

# Every tool Codex offers besides MCP, the shell and viewing images, off.
DISABLED = ("multi_agent", "apps", "plugins", "browser_use", "browser_use_external", "computer_use",
            "image_generation", "sleep_tool", "goals", "tool_suggest", "skill_search", "in_app_browser",
            "shell_snapshot", "hooks", "remote_plugin", "skill_mcp_dependency_install", "workspace_dependencies")


def codex_config(port, model, effort):
    features = "\n".join(f"{name} = false" for name in DISABLED)
    return (f'model = "{model}"\nmodel_reasoning_effort = "{effort}"\napproval_policy = "never"\n'
            f'sandbox_mode = "danger-full-access"\nweb_search = "disabled"\n\n[features]\n{features}\n\n'
            f'[features.code_mode]\ndirect_only_tool_namespaces = ["mcp__robot"]\n\n'
            f'[features.multi_agent_v2]\nmax_concurrent_threads_per_session = 1\n\n'
            f'[mcp_servers.robot]\nurl = "http://127.0.0.1:{port}/mcp"\nstartup_timeout_sec = {MCP_STARTUP_SECONDS}\n'
            f'tool_timeout_sec = 600\ndefault_tools_approval_mode = "approve"\nstartup_readiness = "catalog"\n')


def require_auth(config):
    auth = codex_auth(config)
    if not auth.is_file():
        raise FileNotFoundError(f"Codex auth.json not found at {auth}; sign in with `codex login` or set [auth].codex")
    return auth


def setup(scratch, port, spec, config):
    """The Codex home in `scratch` with its config, read-only, and a copy of `auth.json`; returns (mounts, env, secrets)."""
    home = scratch / "codex"
    home.mkdir()
    shutil.copy2(require_auth(config), home / "auth.json")
    (scratch / "config.toml").write_text(codex_config(port, spec["policy"], spec["effort"]))
    mounts = [(home, "/codex", "rw"),
              (scratch / "config.toml", "/codex/config.toml", "ro")]
    env = {"CODEX_HOME": "/codex", "HOME": "/codex"}
    return mounts, env, {}


def command(spec, attempt, message):
    """The command line of attempt `attempt`, which says `message`; later attempts continue the session."""
    resume = ["resume", "--last"] if attempt else []
    return ["codex", "exec", "--json", "--skip-git-repo-check", *resume, message]


def completed(events):
    """Only a completed turn can be continued."""
    types = {event.get("type") for event in events}
    return "turn.completed" in types and "turn.failed" not in types


def usage(events):
    total = {}
    for event in events:
        if event.get("type") == "turn.completed":
            for key, value in event.get("usage", {}).items():
                total[key] = total.get(key, 0) + value
    return total

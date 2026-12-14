"""Claude Code as an LLM agent's CLI (`agent`): its home, command line, failures and usage.

Headless (`-p`, stream-json), with the episode server as its only MCP server and Bash and Read as its
only built-in tools; no settings file is read and permissions are skipped, the container being the
sandbox.  Claude Code's own command sandbox needs mounts the container does not allow.  It signs in
with `[auth].claude_oauth_token` from `runtime.toml`, passed into the container via environment and
never placed on a command line; bash runs without it (`Dockerfile`).
"""

import json


def require_auth(config):
    token = config.get("auth", {}).get("claude_oauth_token", "")
    if not token:
        raise PermissionError("Set [auth].claude_oauth_token in runtime.toml to run Claude Code")
    return token


def setup(scratch, port, spec, config):
    """A fresh Claude Code home in `scratch` and the MCP config; returns (mounts, env, secrets)."""
    token = require_auth(config)
    home = scratch / "claude"
    home.mkdir()
    (scratch / "mcp.json").write_text(json.dumps({"mcpServers": {"robot": {"type": "http",
                                                                          "url": f"http://127.0.0.1:{port}/mcp"}}}))
    mounts = [(home, "/claude", "rw"), (scratch / "mcp.json", "/mcp.json", "ro")]
    env = {"CLAUDE_CONFIG_DIR": "/claude", "HOME": "/claude", "DISABLE_AUTOUPDATER": "1"}
    return mounts, env, {"CLAUDE_CODE_OAUTH_TOKEN": token}


def command(spec, attempt, message):
    """The command line of attempt `attempt`, which says `message`; later attempts continue the session."""
    resume = ["--continue"] if attempt else []
    return ["claude", "-p", "--output-format", "stream-json", "--verbose", "--model", spec["policy"],
            "--effort", spec["effort"], "--mcp-config", "/mcp.json", "--strict-mcp-config", "--tools", "Bash,Read",
            "--setting-sources", "", "--dangerously-skip-permissions", *resume, message]


def completed(events):
    """Only a successful CLI result can be continued."""
    results = [event for event in events if event.get("type") == "result"]
    return bool(results) and all(event.get("is_error") is False for event in results)


def usage(events):
    """Token totals under Codex's keys: input (cached and cache writes included), cached input,
    cache writes, output (thinking included) and thinking."""
    total = {}
    for event in events:
        if event.get("type") == "result":
            for model in event.get("modelUsage", {}).values():
                cached = model.get("cacheReadInputTokens", 0)
                cache_write = model.get("cacheCreationInputTokens", 0)
                tokens = {"input_tokens": model.get("inputTokens", 0) + cached + cache_write,
                          "cached_input_tokens": cached,
                          "cache_write_input_tokens": cache_write,
                          "output_tokens": model.get("outputTokens", 0),
                          "reasoning_output_tokens": model.get("thinkingTokens", 0)}
                for key, value in tokens.items():
                    total[key] = total.get(key, 0) + value
    return total

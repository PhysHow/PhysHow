"""One episode served to an LLM policy as MCP tools over streamable HTTP.

The episode lives on one worker thread (its GL context belongs to it), so calls run one at a
time.  The host posts `/finish` with its reason once the policy exits; the server then ends
and films the episode and exits.

    python -m physhow.eval.llm.server EPISODE_DIR --port-file PATH
"""

import argparse
import asyncio
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

import uvicorn
from mcp.server.mcpserver import Image, MCPServer
from mcp_types import CallToolResult, TextContent
from pydantic import ConfigDict, Field, create_model
from starlette.requests import Request
from starlette.responses import JSONResponse

from physhow.eval.episode import Episode
from physhow.eval.llm.tools import Tools
from physhow.eval.robot import COORDINATES
from physhow.robot.model import ARM, HAND

Vector = Annotated[list[float], Field(min_length=3, max_length=3)]


def move_targets():
    """The argument model of a move: the tool pose and the base's `COORDINATES`."""
    tool = {"x": float, "y": float, "z": float, "approach": Vector, "jaw": Vector}
    fields = {key: (kind | None, None) for key, kind in tool.items()}
    fields |= {key: (float | None, None) for key in COORDINATES}
    return create_model("Targets", __config__=ConfigDict(extra="forbid"),
                        __doc__="The tool pose and body coordinates a move goes to; anything left out keeps its value.",
                        **fields)


def app(tools, worker, stop):
    """The episode's MCP server, running everything on `worker`; `/finish` calls `stop()`."""
    server = MCPServer("robot", version="1")
    episode = tools.episode
    Targets = move_targets()
    reflex_force = ARM.reflex_force

    async def call(name, arguments):
        return await asyncio.get_running_loop().run_in_executor(worker, _call, name, arguments)

    def _call(name, arguments):
        if episode.result is not None:
            return over(is_error=True)
        state, images, error = tools.call(name, arguments)
        if episode.result is not None:
            return over(is_error=False)
        content = [TextContent(type="text", text=json.dumps({"error": error, **state} if error else state))]
        for camera, path in images.items():
            content += [TextContent(type="text", text=f"{camera} camera:"), Image(path=path).to_image_content()]
        return CallToolResult(content=content, is_error=bool(error))

    def over(is_error):
        return CallToolResult(content=[TextContent(type="text", text="The episode is over.")],
                              is_error=is_error)

    @server.tool()
    async def observe() -> CallToolResult:
        """The robot's current state and its camera images; does nothing."""
        return await call("observe", {})

    @server.tool()
    async def move(targets: Targets,
                   max_force: Annotated[float, Field(gt=0, le=reflex_force)] = reflex_force,
                   seconds: Annotated[float | None, Field(gt=0, le=600.0)] = None) -> CallToolResult:
        """One straight-line motion of the tool pose and/or the body from the current arm
        configuration, for approaching, touching and moving held or attached things. Name only what should change;
        everything not named keeps its current value. max_force (N) stops the move early once the
        force on the hand rises that much. seconds, if given, makes the move take at least that
        many simulated seconds along the same line, slower throughout."""
        arguments = {"targets": targets.model_dump(exclude_none=True), "max_force": max_force}
        return await call("move", arguments if seconds is None else {**arguments, "seconds": seconds})

    @server.tool()
    async def travel(targets: Targets,
                     max_force: Annotated[float, Field(gt=0, le=reflex_force)] = reflex_force) -> CallToolResult:
        """Take the arm and the body to the targets along a planned path that avoids the scene; the
        path is not a straight line and the arm configuration is chosen for you. Name only what
        should change; everything not named keeps its current value. max_force (N) stops the motion
        early once the force on the hand rises that much."""
        return await call("travel", {"targets": targets.model_dump(exclude_none=True), "max_force": max_force})

    @server.tool()
    async def gripper(width: Annotated[float, Field(ge=0.0, le=HAND.max_width)],
                      force: Annotated[float, Field(gt=0, le=HAND.grip_force)] = HAND.grip_force) -> CallToolResult:
        """Open the jaw to `width` metres, or close it with width 0, pushing with at most `force` N
        until the next gripper command."""
        return await call("gripper", {"width": width, "force": force})

    @server.tool()
    async def wait(seconds: Annotated[float, Field(gt=0)]) -> CallToolResult:
        """Hold the robot still and let `seconds` of simulated time pass; once everything has come
        to rest, what is left passes at once (drying, heating, a timer)."""
        return await call("wait", {"seconds": seconds})

    @server.tool()
    async def give_up(reason: str) -> CallToolResult:
        """End the episode as a failure."""
        return await call("give_up", {"reason": reason})

    @server.custom_route("/finish", methods=["POST"])
    async def finish(request: Request) -> JSONResponse:
        reason = (await request.json())["reason"]
        result = await asyncio.get_running_loop().run_in_executor(worker, episode.finish, reason)
        stop()
        return JSONResponse(result)

    return server.streamable_http_app()


def serve(directory, port_file):
    """Serve the episode until `/finish`, then film it; the port is written to `port_file`."""
    spec = json.loads((directory / "spec.json").read_text())
    worker = ThreadPoolExecutor(max_workers=1)
    episode = worker.submit(Episode, spec["env"], directory, seed=spec["seed"],
                            sim_seconds=spec["budget"]["sim_seconds"]).result()
    tools = Tools(episode, spec["budget"])
    listener = socket.create_server(("127.0.0.1", 0))
    web = uvicorn.Server(uvicorn.Config(app(tools, worker, lambda: setattr(web, "should_exit", True)),
                                        log_level="warning", lifespan="on", timeout_graceful_shutdown=5))
    staged = port_file.with_suffix(".staged")
    staged.write_text(str(listener.getsockname()[1]))
    staged.replace(port_file)
    asyncio.run(web.serve(sockets=[listener]))
    worker.submit(episode.film).result()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port-file", type=Path, required=True)
    args = parser.parse_args()
    serve(args.directory, args.port_file)


if __name__ == "__main__":
    main()

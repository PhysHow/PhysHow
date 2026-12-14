"""The calls an LLM policy drives the robot with and their budgets.

`move`, `travel`, `gripper` and `wait` act (`control`), `observe` only looks, `give_up` ends the episode.  Every
call answers with the robot's state and a picture from each camera, and is logged to
`calls.jsonl`.  The judge's monitor ends the episode in the frame it reports success or damage
(`Episode.run`).  Running out of calls or simulated seconds ends the episode; the simulated seconds
also bound a call at control-frame boundaries.
"""

import json
import time

from physhow.eval.episode import rounded
from physhow.eval.llm import control
from physhow.eval.robot import proprioception

NAME = "tools"


class Tools:
    """The calls of one episode, within `budget`: `{"calls", "sim_seconds"}`."""

    def __init__(self, episode, budget):
        self.episode, self.budget = episode, budget
        (episode.out / "calls.jsonl").touch()

    def remaining(self):
        episode = self.episode
        return {"calls": self.budget["calls"] - episode.used["calls"],
                "sim_seconds": round(self.budget["sim_seconds"] - episode.sim_seconds(), 1)}

    def observe(self):
        """The robot's state and a picture from each camera, written to disk."""
        episode = self.episode
        images = episode.save({camera: episode.cameras.rgb(camera) for camera in episode.cameras.names})
        state = {"observation": episode.observations - 1, "time_s": episode.sim_seconds(),
                 **proprioception(episode.world), "remaining": self.remaining()}
        return rounded(state), images

    def call(self, tool, arguments):
        """Run one call: `(state, images, error)`; state is None once the episode is over."""
        episode = self.episode
        episode.used["calls"] += 1
        episode.recorder.step, episode.recorder.call = episode.used["calls"], tool
        started = time.time()
        error, outcome, images, state = None, {}, {}, None
        try:
            if tool == "move":
                episode.used["actions"] += 1
                outcome = episode.run(control.move, episode.world, arguments["targets"], arguments["max_force"],
                                      arguments.get("seconds"))
            elif tool == "travel":
                episode.used["actions"] += 1
                outcome = episode.run(control.travel, episode.world, arguments["targets"], arguments["max_force"])
            elif tool == "gripper":
                episode.used["actions"] += 1
                outcome = episode.run(control.gripper, episode.world, arguments["width"], arguments["force"])
            elif tool == "wait":
                episode.used["actions"] += 1
                outcome = episode.run(control.wait, episode.world, arguments["seconds"])
            elif tool == "give_up":
                episode.finish("give_up", note=arguments["reason"])
            else:
                assert tool == "observe", tool
        except control.Rejected as rejected:
            error = str(rejected)
        if episode.result is None and episode.used["calls"] >= self.budget["calls"]:
            episode.finish("call_budget")
        if episode.result is None:
            state, images = self.observe()
            if outcome:
                state = {"outcome": rounded(outcome), **state}
        with (episode.out / "calls.jsonl").open("a") as log:
            log.write(json.dumps({"call": episode.used["calls"], "tool": tool, "arguments": arguments,
                                  "error": error, "outcome": rounded(outcome),
                                  "observation": None if state is None else state["observation"],
                                  "sim_time_s": round(episode.sim_seconds(), 3), "frame": episode.frame(),
                                  "wall_s": round(time.time() - started, 3)}) + "\n")
        return state, images, error

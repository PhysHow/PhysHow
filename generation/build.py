"""`python -m generation.build <asset dir>...`: run each directory's `program.py` in Blender,
which writes `model.json`, `meshes/`, `textures/` and `model.blend` into that directory."""

import json
import os
import subprocess
import sys
from pathlib import Path

from generation import BLENDER
from physhow import constants

# Lines of Blender's output shown when a program fails.
LOG_TAIL = 60


def run(program, params, directory):
    """Run `program` in Blender with `params`, exporting into `directory`; returns `model.json`."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").unlink(missing_ok=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(constants.CODE_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]))
    command = [BLENDER, "--background", "--factory-startup", "--python-use-system-env",
               "--python-exit-code", "1", "--python", str(program), "--", json.dumps(params), str(directory)]
    done = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = "\n".join(done.stdout.splitlines()[-LOG_TAIL:])
    assert done.returncode == 0, f"{program} {json.dumps(params)} failed in Blender:\n{log}"
    assert (directory / "model.json").is_file(), f"{program} exported nothing: it does not end with fa.export()"
    return json.loads((directory / "model.json").read_text())


def main(directories):
    for directory in map(Path, directories):
        model = run(directory / "program.py", {}, directory)
        print(f"{directory}: {len(model['links'])} links, {len(model['joints'])} joints, "
              f"{len(model['excludes'])} excludes")


if __name__ == "__main__":
    main(sys.argv[1:])

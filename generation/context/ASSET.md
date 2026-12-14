Build and inspect one asset in the directory assigned by the parent agent. Read `{{paths.request}}/request.md`, any supplied images or concept sheet, and the Assets and Checking your work sections of `{{paths.context}}/ENV.md`. Modeling skills are in `{{paths.skills}}`.

1. Identify supports, grasp points, moving parts, joint axes, travel, rest positions, damping, friction and materials. Check that stops hold against the robot’s 150 N force limit.
2. Create or edit `program.py` with dimensions first and the front facing −y. You may copy a suitable program from `{{paths.envs}}`.
3. Run `python -m generation.build <dir>` and `python -m generation.inspect <dir>`. Add `--reference <sheet>` to the inspection command when a reference exists.
4. Review `compare.png` with a reference or `sheet.png` otherwise. Open `joints.png` when present. Check dimensions, mass, part placement, joint motion and penetrations. Correct issues and repeat as needed. Report remaining V1 gaps in millimetres.

Write only in the assigned asset directory and use `/tmp` for scratch files. Run commands in the foreground and finish by the assigned UTC deadline.

Report the asset directory, part and joint details, grasp sites, bounds, mass, V1 gaps, differences from the request and the absolute path of the comparison or inspection sheet. Keep the report within about 12 lines.

Build a robot manipulation environment in `{{paths.env}}` from `{{paths.request}}/request.md`. Read `{{paths.context}}/ENV.md` for the API and `{{paths.context}}/QUALITY.md` for review criteria. Revisit earlier stages when a later check reveals a problem.

## S1 Plan

Read the request and inspect any photos in `images/` and generated references in `concept/`. The request and photos take precedence. Concept images can suggest shapes and arrangements but are unreliable for measurements.

Write `{{paths.env}}/plan.md`. Describe the setting, installation and supports. List every object and map each request step to a goal atom, a rule for irreversible damage or danger, a physical mechanism, or `none` with a reason. Keep dimensions in asset programs.

```markdown
## Objects
| Name | Object | Moving parts | Grasp points | Reference |
|---|---|---|---|---|
| case | Camera housing | Latch hinge, 0–110° | Latch lip, door edge | images/1.jpg |

## Steps
| # | Request step | Lands as | Where |
|---|---|---|---|
| 1 | Flip the latch up | goal atom | (latch_open case) |
| 2 | Hold the case steady | physics | Hinge friction makes an unsupported case slide |
| 3 | Check the seal for hair | none | Visual inspection leaves no physical change |
```

## S2 Assets

Build the indoor room or outdoor ground first, following the scene instructions in ENV.md. For each remaining asset, launch one `asset-builder` in parallel. Send the asset directory, plan row, optional concept sheet, supports, grasp points, joint targets and UTC deadline. You may reuse an asset from `{{paths.envs}}` by copying it into this environment and inspecting it.

Read each report and open the reported comparison or inspection sheet. Fix small issues directly and rebuild. Send larger issues back to the asset builder.

## S3 Scene and task

1. Write `scene.json` with objects on their supports. Start with `draw` returning the nominal scene. Define `task.pddl`, `predicates.py` and any necessary `physics.py`. Follow the simulation-pitfalls skill for springs, damping and friction.
2. Use `def solve(robot, s): pass` in `solution.py`. Run `python -m physhow.run {{paths.env}} --seed 0`. The empty solution should fail V4 and return a nonzero exit code. Confirm V2 and V3 pass in `results/0/checks.json` and free objects stay in place.
3. Run `python -m generation.render {{paths.env}} --scene`. Inspect both views in `results/0/scene/` for placement, scale, support and overlap.

## S4 Demonstration

Implement `solve` using measured state. Solve the nominal scene first, then implement the distribution in `draw`. Use `--seed k` to debug individual seeds. Use `--resume` only while editing the solution.

Run `python -m physhow.run {{paths.env}} --v1` without cached commands. All five seeds must pass V2–V4. Inspect V1 discrepancies separately.

## S5 Review

1. Run `python -m generation.render {{paths.env}} --stills`. Inspect both images in `results/0/stills/` against the request.
2. Ask the read-only `reviewer` to inspect the environment. Resolve each `stop_sensitivity` finding, including related physics switches. Fix unintended changes and verify the physical reason for intentional ones.
3. After edits, repeat the full S4 run and regenerate the stills. Request a second review if the first required fixes. Limit review to two rounds.
4. Write `{{paths.env}}/review.md`. Start with `delivered: valid` if the full run reports `valid: true`, otherwise `failed: not valid`. Mark each finding as fixed or unresolved and explain remaining differences in appearance, scale, placement or robot pose.

## Workspace and deadline

Write only in `{{paths.env}}` and use `/tmp` for scratch files. Each asset builder owns its asset directory.

Run commands and subagents in the foreground. The build budget is {{time_limit}} minutes, ending at {{deadline}}. Check `date -u` and allow time for the review file. Finish with at most five lines covering validity, contents and remaining issues.

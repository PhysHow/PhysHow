Review `{{paths.env}}` against `{{paths.request}}/request.md`. Keep the source files unchanged. Save extracted frames in `/tmp/review/`.

## Evidence

1. Read `{{paths.context}}/QUALITY.md`, `{{paths.skills}}/simulation-pitfalls/SKILL.md`, the request and any photos. Use generated concept images only as secondary references.
2. Compare `plan.md`, `task.pddl`, the scene, asset programs and `solution.py`. Read the predicates and any physics extension line by line. Consult `{{paths.code}}/physhow/` for API details.
3. Review each asset’s V1 measurements and each seed’s V2–V4 results in `results/checks.json`. Inspect each seed’s `stop_sensitivity` findings. Check that slight stop compression and actual withdrawal produce the intended predicate and physics transitions.
4. Inspect `results/0/scene.json`, both Blender stills, the timeline and the MuJoCo video. Check one frame per second, then every frame near each goal transition. The video runs at 3× speed, so video frame `n` corresponds to timeline frame `3n`.

## Review criteria

- Verify that each request step maps to the correct goal, rule, physical mechanism or justified omission. Flag goals already satisfied at the start and constraints unrelated to irreversible damage or danger.
- Check object identity, scale, mounting, support and grasp points. Allow adjustments for robot reach and physical tolerances.
- Check each moving part for clearance, load, friction, stops, redundant constraints and unstable springs. Trace goal transitions to real interactions in the video.
- Check that the scene varies meaningfully and that the solution uses measured poses. Flag fixed trajectories, hard-coded world targets and searches over candidate stands.

## Extract video frames

Supply the first frame, last frame and stride after the video path.

```bash
mkdir -p /tmp/review && python - "{{paths.env}}/results/0/video.mp4" 0 100000 30 <<'EOF'
import sys, imageio.v2 as imageio
path, first, last, step = sys.argv[1], *map(int, sys.argv[2:])
for i, frame in enumerate(imageio.get_reader(path)):
    if first <= i <= last and (i - first) % step == 0:
        imageio.imwrite(f"/tmp/review/{i:05d}.png", frame)
EOF
```

## Output

Return a short numbered list ordered by impact. Give the observation, its consequence and a source line or image frame for each finding. If there are no significant issues, say so in one line.

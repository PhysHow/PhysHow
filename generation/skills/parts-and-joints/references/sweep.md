# Sweeping joints

`python -m generation.inspect <asset dir>` loads the built asset into MuJoCo the way a scene loads it, with its joints, Mimic equalities and excludes, and prints per joint:

- the world direction positive travel moves the part's centre of mass, and the asset side that is (front −y, right +x, up +z). It agrees with `axis × (centroid − anchor)` for a hinge and with `axis` for a slide.
- the penetrating part pairs and their depth at 9 values over the range, the other joints at rest. A Mimic follower moves with its leader and is swept with it.
- for each pair of joints, the poses of a 5 × 5 grid over both ranges where something penetrates.

Flush contact has depth 0 and does not print. Nine samples find a swing into a neighbour; a contact first printed at one sample may start anywhere after the sample before it. `joints.png` shows each joint at both ends of its range.

## Reading V2

V2 runs in `python -m physhow.run <env>` and writes `checks.json` `v2`:

| `stage`, `said` | Cause | Fix |
|---|---|---|
| `overlap`, `<geom> × <geom> N mm` | two objects of the scene overlap by more than `GEOM_TOL` at the start | move the object in `scene.json` or the faces in the asset program |
| `support`, `<object> is not supported` | a fixed object touches (within `GEOM_TOL`) no chain of fixed objects down to the lowest one: it floats, or rests only on movable objects | move it in `scene.json` onto the floor or onto a fixed object that reaches it |
| `initialize`, `<object> moves …, <part> +X` | a joint left its starting value by X: an overlap across that joint pushed it, or nothing holds it there (see "Rest" in SKILL.md) | make the parts flush or gapped; move the start to a range end or contact, or add joint `friction` |
| `initialize`, `<object>/<part> at X rad is past its stops` | a deep overlap across that joint threw the part through its range end | remove the overlap at the drawn pose |
| `initialize`, `<object> moves N mm` | the whole object slid or tipped | its support or its stance, not its joints |

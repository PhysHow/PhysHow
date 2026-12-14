# Findings to fixes

Each row starts from what `python -m generation.inspect` prints, then gives what it usually means and the edit in `program.py`. V2 messages from `physhow.run` are read in `parts-and-joints/references/sweep.md`, "Reading V2".

## Box and mass

| Printed | Usually means | Edit |
|---|---|---|
| `size` differs from the overall dimension by more than 1 mm | a shape's extent or `at` was typed as a second literal; or a part reaches past the outline | derive each coordinate from the dimension constants; print `fa.bounds(part)` per part to find the one setting the extreme |
| `low` z below 0 where the asset should stand on its origin | shapes drawn about their centre | shift the shapes up by −`low` z, or set the scene z to the support's top minus `low` z |
| `total` several times the product's mass | solid collision geometry for a hollow housing | model the walls with `fa.box_shell` or `fa.revolve_shell`, or set a single-material housing's density to its target mass divided by its total collision volume |
| one part heavier than its shapes suggest | overlapping collision pieces count the shared volume twice | end one piece on the other's face |

## V1

| Printed | Usually means | Edit |
|---|---|---|
| `FAIL`, `visible surface ... to collision at most X mm, at p` | visual surface at `p` with no piece near it: a `fa.visual` with too few `fa.collide` calls, or a native mesh whose SUBSURF, BEVEL or SOLIDIFY moved the surface | add or grow a piece over that region; take a `hull` of the evaluated vertices of that convex region |
| `FAIL`, `collision surface ... to visual at most X mm, on <piece> at p` | the named piece covers air: one `hull` over a concave region (shell, L, hole), or a piece sized from a stale number | split it into one convex piece per region; size it from the visual's numbers |
| `<asset>/<part>: no collision` | a visual of that part has no `fa.collide` | add its pieces, or use a `generation.author` shape |

## Joints

| Printed | Usually means | Edit |
|---|---|---|
| `range` is not the travel you meant, or `range None` on a door | wrong `range` in the `Hinge`/`Slide` | set `(low, high)` with 0 at the closed end |
| `+ moves ... towards [..] (<side>)` on the wrong side: a door into its body, a lid downward, a drawer backward | the axis sign is wrong | negate `axis`; never swap or negate `range` |
| `+ turns about its axis ... through its centre of mass` on a door, lid or lever | `anchor` sits at the part's centre, not on its hinge line | move `anchor` to the hinge edge and redraw the part's shapes relative to it; right as printed for a knob or wheel |
| a pair at `+0.0000` | parts across the joint overlap as drawn by more than V2's 1 mm tolerance; V2 will throw the part | compute the mating face from the neighbour so the two sit flush or gapped |
| the same pair at every value with a similar depth | the pieces meeting at the pivot: knuckle and pin, barrel and socket | `fa.exclude(a, b)`, with the closing end of `range` where their closed contact was |
| a pair that appears from some value on and deepens | `anchor` inside the leaf, so its back edge swings into the neighbour; or `range` runs past where the part physically stops | move `anchor` to the outer corner of the hinge edge; shorten `range` only when the object really stops there |
| `<one> × <two>: K of 25 poses with contact` | two moving parts reach each other (double doors, a door and a drawer) | move or shorten one part, or narrow a range; leave it when those poses never occur in use |
| a Mimic follower's `+ moves` line points the wrong way | the follower's axis or the multiplier sign | negate the follower's `axis`, keeping `multiplier` positive for mirrored pairs |

## compare.png

| Seen | Trust | Edit |
|---|---|---|
| a part in the reference is missing from the sheet (handle, knob, foot) | the picture, when `request.md` or the task needs that part | add the shape on the part it moves with |
| a part shows in the wrong panel: a handle on the back, a hinge on the wrong side | the picture; the front is −y and the right +x | negate that coordinate; then check the joint's `+ moves` line again |
| a part looks too tall, thin or long | the numbers: the reference is not to scale | change it only when `size` or `fa.bounds` disagrees with the stated dimensions |

## The loop

Build, inspect, then fix in this order: V1 `FAIL`, penetration at rest, wrong direction, penetration over the travel, and the pictures last. Rebuild after each round. Do not finish on a penetration at rest. V1 is reported and decides nothing: fix what a reasonable edit fixes and report what remains.

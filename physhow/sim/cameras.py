"""The cameras a run is filmed from, chosen once per film by one rule for any simulator.

The simulator hands `Cameras` its film as frames, each with
- `tool`, the tool point, and `root`, the robot's root, world m;
- `contacts`: `[(point, (shape, shape), (body, body))]`, the shapes touching each other and their bodies;
- `bounds(shapes)`: the world box `(low, high)` of those collision shapes;
- `blockers(starts, ends)`: per line from `starts[i]` to `ends[i]`, the body of the first drawn surface on it
  and its distance, m, else `(None, None)`;
and the robot's bodies, its hand's bodies (`hand`, part of `robot`), the bodies of the things that can be
moved and the robot's collision shapes.
"""

import numpy as np

from physhow.transforms import mat_to_quat, quat_to_mat

# One view, px; the film puts the wide and detail views side by side.
VIEW_WIDTH = 960
VIDEO_HEIGHT = 720
# Vertical field of view, degrees: the detail view's, and the wide view's candidates in order.
CAMERA_FOVY = 45.0
CAMERA_FOVYS = (45.0, 60.0, 75.0, 90.0)
# Wide view pitches below horizontal in preference order, degrees; framing slack.
CAMERA_PITCHES = (30.0, 45.0, 15.0, 60.0)
CAMERA_MARGIN = 1.05
# Gap a camera keeps from geometry behind it, m.
CAMERA_CLEARANCE = 0.05
CAMERA_AZIMUTH_OFFSET = 30.0  # degrees from the direction the robot works in
CAMERA_DETAIL_AZIMUTH_OFFSET = 50.0
CAMERA_HEADINGS = 12  # headings around the subject each view chooses among
# Detail view pitches below horizontal in preference order, degrees.
CAMERA_DETAIL_PITCHES = (40.0, 20.0, 60.0, 0.0, -30.0)
CAMERA_DETAIL_DISTANCE = 0.55  # m from the focus
# Detail view: at least this long per one-step turn, s; a turn costs this much hidden time, s.
CAMERA_DETAIL_PAN = 1.0
CAMERA_DETAIL_TURN = 0.2
# Corners of a unit box.
SIGNS = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])


class Cameras:
    """Wide and detail views of a film: the wide view frames the robot and what the hand touches with the
    hand in sight in the most frames; the detail view follows the focus (`targets`) and pans along the course
    that hides it least.  `wide` is `(lookat, azimuth, elevation, distance, fovy)`; per frame, `lookat` is the
    detail view's and `pan` its `(azimuth, elevation)`, degrees, at `CAMERA_DETAIL_DISTANCE` and
    `CAMERA_FOVY`."""

    def __init__(self, frames, robot, hand, movable, own, rate):
        self.robot, self.hand, self.movable, self.rate = frozenset(robot), frozenset(hand), frozenset(movable), rate
        low, high, heading, targets = self._extent(frames(), own)
        self.lookat = eased([detail[0] for _, detail in targets], rate)
        centre = (low + high) / 2.0
        first = next(iter(frames()))

        def stood(forward):
            """`(eye, fovy, share of the box's depth that fits)` of the wide view along `forward`: the
            eye stays short of the first geometry the line back meets after it leaves the box."""
            leave = np.min((high - low) / 2.0 / np.maximum(np.abs(forward), 1e-9))
            edge = centre - leave * forward
            ahead = first.blockers([edge], [edge - 100.0 * forward])[0][1]
            free = np.inf if ahead is None else leave + ahead - CAMERA_CLEARANCE
            for fovy in CAMERA_FOVYS:
                back = framing(low, high, forward, fovy)
                if back <= free:
                    return centre - back * forward, fovy, 1.0
            return centre - max(free, 0.0) * forward, CAMERA_FOVYS[-1], max(free, 0.0) / back

        headings = 360.0 * np.arange(CAMERA_HEADINGS) / CAMERA_HEADINGS
        wide = [(h, k, *stood(sight(h, pitch))) for k, pitch in enumerate(CAMERA_PITCHES) for h in headings]
        details = [(h, k, sight(h, pitch)) for k, pitch in enumerate(CAMERA_DETAIL_PITCHES) for h in headings]
        clear = self._clear(frames(), targets, [eye for _, _, eye, _, _ in wide], [one for _, _, one in details])
        clear = [np.asarray(one, bool).reshape(-1, len(candidates)) for one, candidates in zip(clear, (wide, details))]

        def apart(h, offset):
            return abs((h - heading - offset + 180.0) % 360.0 - 180.0)

        seen = clear[0].sum(axis=0)
        best = min(range(len(wide)), key=lambda i: (-seen[i], -wide[i][4], wide[i][3], wide[i][1],
                                                    apart(wide[i][0], CAMERA_AZIMUTH_OFFSET)))
        h, k, eye, fovy, _ = wide[best]
        self.wide = (centre, h, -CAMERA_PITCHES[k], float(np.linalg.norm(centre - eye)), fovy)
        self.pan = self._pan(clear[1], [(h, -CAMERA_DETAIL_PITCHES[k]) for h, k, _ in details], len(headings),
                             [k + 1e-3 * apart(h, CAMERA_DETAIL_AZIMUTH_OFFSET) / 180.0 for h, k, _ in details])

    def _extent(self, frames, own):
        """The box of the robot, the movable things the hand touches and the points where it touches fixed ones,
        the robot's working heading, degrees, each `targets`."""
        low, high, reach, targets = np.full(3, np.inf), np.full(3, -np.inf), np.zeros(2), []
        for frame in frames:
            touched = [(point, shape, body) for point, shapes, bodies in frame.contacts
                       for shape, body, other in ((shapes[0], bodies[0], bodies[1]), (shapes[1], bodies[1], bodies[0]))
                       if other in self.hand and body not in self.robot]
            box = frame.bounds(list(own) + [shape for _, shape, body in touched if body in self.movable])
            points = np.array([box[0], box[1]] + [point for point, _, body in touched if body not in self.movable])
            low, high = np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
            reach += (frame.tool - frame.root)[:2]
            targets.append(self.targets(frame))
        return low, high, np.degrees(np.arctan2(reach[1], reach[0])), targets

    def targets(self, frame):
        """Per view, the point to keep in sight and the bodies that show it.  The wide view keeps the hand: the
        tool, shown by the hand and the things that can be moved.  The detail view keeps where the work happens:
        the contact nearest the tool between the hand or what it touches and the rest of the world, shown by what
        the hand touches and the rest's body; else the tool, shown by the hand and what it touches."""
        tool, hand, robot = frame.tool, self.hand, self.robot
        pairs = [(point, bodies) for point, _, bodies in frame.contacts]
        held = hand | ({body for _, pair in pairs if hand & set(pair) for body in pair} - robot)
        found = [(point, (held - hand) | {other}) for point, pair in pairs for body, other in (pair, pair[::-1])
                 if body in held and other not in held and other not in robot]
        return (tool, self.movable), min(found, key=lambda one: np.linalg.norm(one[0] - tool), default=(tool, held))

    def _clear(self, frames, targets, eyes, sights):
        """Per view, per frame: whether its target is in clear sight from each wide `eyes` and detail `sights`."""
        clear = [[], []]
        for frame, both, lookat in zip(frames, targets, self.lookat):
            starts = (eyes, [lookat - CAMERA_DETAIL_DISTANCE * one for one in sights])
            for view, (point, shown) in enumerate(both):
                # The first thing the eye meets towards the target, even a solid it is in, hides it unless it shows it.
                blockers = frame.blockers(starts[view], [point] * len(starts[view]))
                clear[view].append([body is None or body in shown for body, _ in blockers])
        return clear

    def _pan(self, clear, angles, headings, rank):
        """The detail view's `(azimuth, elevation)` per frame, degrees: per span of `CAMERA_DETAIL_PAN`,
        the neighbour-step course over `angles` that hides the focus least, interpolated between spans."""
        span = max(1, round(CAMERA_DETAIL_PAN * self.rate))
        frames, count = clear.shape
        pitches = sorted({elevation for _, elevation in angles})

        def near(i):
            j, k = i % headings, i // headings
            others = {k * headings + (j + step) % headings for step in (-1, 1)}
            for step in (-1, 1):
                other = pitches.index(angles[i][1]) + step
                if 0 <= other < len(pitches):
                    others |= {n for n in range(count) if n % headings == j and angles[n][1] == pitches[other]}
            return others - {i}

        neighbours = [near(i) for i in range(count)]
        starts = range(0, frames, span)
        # The least cost of a course ending on each candidate, span by span, and where each came from.
        cost, back = np.zeros(count), []
        for start in starts:
            unseen = (~clear[start:start + span]).sum(axis=0) / self.rate + 1e-3 * np.asarray(rank)
            came = np.arange(count)
            if back or start:
                moved = [min(neighbours[i], key=lambda n: cost[n]) for i in range(count)]
                turn = np.array([cost[n] for n in moved]) + CAMERA_DETAIL_TURN
                came = np.where(turn < cost, moved, came)
                cost = np.minimum(turn, cost)
            back.append(came)
            cost = cost + unseen
        course = [int(np.argmin(cost))]
        for came in back[:0:-1]:
            course.append(int(came[course[-1]]))
        course.reverse()
        azimuth = np.degrees(np.unwrap(np.radians([angles[i][0] for i in course])))
        return eased(np.repeat(np.stack([azimuth, [angles[i][1] for i in course]], axis=1), span, axis=0)[:frames],
                     self.rate)

    def at(self, frame):
        """`{"wide", "detail"}` at `frame` (the detail view's pan step): each view's world-frame `position`,
        unit `forward` and `up`, and `fovy`, degrees."""
        lookat, azimuth, elevation, distance, fovy = self.wide
        detail = self.pan[min(frame, len(self.pan) - 1)]
        return {"wide": orbit(lookat, azimuth, elevation, distance, fovy),
                "detail": orbit(self.lookat[min(frame, len(self.lookat) - 1)], *detail, CAMERA_DETAIL_DISTANCE,
                                CAMERA_FOVY)}


def orbit(lookat, azimuth, elevation, distance, fovy):
    """A camera `distance` back from `lookat` looking at `azimuth` degrees from +x, `elevation` degrees up,
    world up on top: its `position`, `forward`, `up` and `fovy`, as MuJoCo places a free camera."""
    azimuth, elevation = np.radians(azimuth), np.radians(elevation)
    forward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    up = np.array([-np.sin(elevation) * np.cos(azimuth), -np.sin(elevation) * np.sin(azimuth), np.cos(elevation)])
    return {"position": (np.asarray(lookat) - distance * forward).tolist(), "forward": forward.tolist(),
            "up": up.tolist(), "fovy": float(fovy)}


def box_bounds(centres, mats, halves):
    """The world box of boxes at `centres` (n, 3), turned by `mats` (n, 3, 3), of half sizes `halves` (n, 3)."""
    half = np.einsum("nij,nj->ni", np.abs(mats), halves)
    return (centres - half).min(axis=0), (centres + half).max(axis=0)


def eased(values, rate):
    """`values` per frame, `rate` a second, averaged over each span of `CAMERA_DETAIL_PAN`, interpolated
    between span middles."""
    frames, span = len(values), max(1, round(CAMERA_DETAIL_PAN * rate))
    starts = range(0, frames, span)
    middles = [min(start + (span - 1) / 2.0, (start + frames - 1) / 2.0) for start in starts]
    means = np.array([np.mean(values[start:start + span], axis=0) for start in starts])
    return np.stack([np.interp(np.arange(frames), middles, column) for column in means.T], axis=1)


def sight(heading, pitch):
    """View direction at `heading` degrees from +x, `pitch` degrees below horizontal."""
    heading, pitch = np.radians(heading), np.radians(pitch)
    return np.array([np.cos(heading) * np.cos(pitch), np.sin(heading) * np.cos(pitch), -np.sin(pitch)])


def framing(low, high, forward, fovy=CAMERA_FOVY):
    """Closest distance back from the centre of box `(low, high)` along `forward` that keeps all corners in view."""
    x, y, z = quat_to_mat(looking(forward)).T

    offsets = SIGNS * (high - low) / 2.0
    tan = np.tan(np.radians(fovy) / 2.0)
    aspect = VIEW_WIDTH / VIDEO_HEIGHT
    # A corner at depth `distance + offset . forward` is in view when its lateral offsets fit the half angle.
    distance = max(np.max(np.abs(offsets @ y) / tan - offsets @ forward),
                   np.max(np.abs(offsets @ x) / (tan * aspect) - offsets @ forward))
    return CAMERA_MARGIN * distance


def looking(forward):
    """Quaternion of a camera looking along `forward`, world up on top (MuJoCo cameras look down -z)."""
    z = -np.asarray(forward, float)
    x = np.cross([0.0, 0.0, 1.0], z)
    x = x / np.linalg.norm(x)
    return mat_to_quat(np.stack([x, np.cross(z, x), z], axis=1))

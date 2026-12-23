"""Low-frame-rate motion model and detection-to-track assignment for the AI Port tracker.

Distances are measured in object sizes (the square root of the box area) in coordinates where one
unit is the frame height, so the same priors apply to every camera aspect ratio and object distance.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass

Box = tuple[float, float, float, float]  # normalized (x1, y1, x2, y2)


@dataclass(frozen=True)
class MotionPrior:
    """How one object type moves, in object sizes and seconds."""

    speed: float  # spread of a new track's unknown velocity, sizes per second
    maneuver: float  # how fast an established velocity can change, sizes per second per sqrt(second)
    pause_factor: float = 1.0  # stillness tolerated after moving, in stationary timeouts

    @property
    def max_speed(self) -> float:
        return 2.5 * self.speed


MOTION_PRIORS: dict[str, MotionPrior] = {
    # A person box is about 1.1 m across (sqrt of 0.7 m x 1.75 m): a brisk walk is ~1.5 sizes/s.
    "person": MotionPrior(speed=1.2, maneuver=0.4, pause_factor=2.0),
    # Dogs and cats are small (~0.7 m), so a trot covers three or four sizes per second.
    "animal": MotionPrior(speed=3.0, maneuver=0.8, pause_factor=2.0),
    # A side-on car is ~2.6 m across: 30 km/h is ~3 sizes/s, but it cannot swerve or stop quickly.
    # Parked vehicles should go quiet after the normal stationary timeout.
    "vehicle": MotionPrior(speed=3.0, maneuver=0.4),
    "licensePlate": MotionPrior(speed=6.0, maneuver=1.2),
    "package": MotionPrior(speed=0.2, maneuver=0.1),
}
DEFAULT_PRIOR = MotionPrior(speed=2.0, maneuver=0.6)

# Chi-square 3-sigma gate for a 2-D position.
MATCH_GATE = 11.8
# Leaving a detection and a track both unmatched costs this much, so a pairing must cost less to be made.
UNMATCHED_COST = MATCH_GATE
_MEASUREMENT_STD = 0.1  # detector jitter of a box center, in object sizes
# Prediction spread, in object sizes, that matches at no extra cost. A vaguer prediction (a new track
# of unknown velocity, or one missing for a while) pays the log of its extra spread, as in a Gaussian
# likelihood, so it does not out-compete "this is a new object" for a detection far away.
CONFIDENT_STD = 0.7
# Cost for a detection's distance from the track's last position, beyond JUMP_FREE object sizes, in
# units of how far that type typically travels in the time since (squared). Among close neighbours
# this favours the track that was actually there over one that merely predicted it, while a lone
# object can still cover the distance.
JUMP_PENALTY = 2.0
JUMP_FREE = 0.5
_SIZE_STD = 0.3  # log-scale change of a box per sqrt(second) before it costs one sigma


def prior_for(object_type: str) -> MotionPrior:
    return MOTION_PRIORS.get(object_type, DEFAULT_PRIOR)


def box_geometry(box: Box, aspect: float) -> tuple[float, float, float]:
    """Center x, center y and size of a normalized box, in frame-height units."""
    x1, y1, x2, y2 = box
    size = math.sqrt(max(1e-8, (x2 - x1) * aspect * (y2 - y1)))
    return (x1 + x2) * 0.5 * aspect, (y1 + y2) * 0.5, size


class Kinematics:
    """Constant-velocity Kalman filter for a box center, one independent [position, velocity] per axis."""

    __slots__ = ("aspect", "axes", "prior", "size", "t_ms")

    def __init__(self, box: Box, t_ms: int, prior: MotionPrior, aspect: float) -> None:
        cx, cy, size = box_geometry(box, aspect)
        var = (_MEASUREMENT_STD * size) ** 2
        vel = (prior.speed * size) ** 2
        self.axes = [(cx, 0.0, var, 0.0, vel), (cy, 0.0, var, 0.0, vel)]
        self.size = size
        self.t_ms = t_ms
        self.prior = prior
        self.aspect = aspect

    def _predicted(self, t_ms: int) -> list[tuple[float, float, float, float, float]]:
        dt = max(0.0, (t_ms - self.t_ms) / 1000)
        q = (self.prior.maneuver * self.size) ** 2
        return [
            (p + v * dt, v, pp + 2 * dt * pv + dt * dt * vv + q * dt**3 / 3, pv + dt * vv + q * dt * dt / 2, vv + q * dt)
            for p, v, pp, pv, vv in self.axes
        ]

    def predicted_center(self, t_ms: int) -> tuple[float, float]:
        dt = max(0.0, (t_ms - self.t_ms) / 1000)
        (px, vx, *_), (py, vy, *_) = self.axes
        return px + vx * dt, py + vy * dt

    def heading_box(self, last_box: Box, seconds: float = 1.0) -> Box:
        """The last box carried along the estimated velocity, to find the edge an object was leaving by."""
        (_, vx, *_), (_, vy, *_) = self.axes
        dx, dy = vx * seconds / self.aspect, vy * seconds
        x1, y1, x2, y2 = last_box
        return x1 + dx, y1 + dy, x2 + dx, y2 + dy

    def has_left_frame(self, t_ms: int, last_box: Box) -> bool:
        """Whether the last box, carried along at the estimated velocity, is now wholly outside the frame."""
        cx, cy = self.predicted_center(t_ms)
        x1, y1, x2, y2 = last_box
        half_w, half_h = (x2 - x1) * self.aspect / 2, (y2 - y1) / 2
        return cx - half_w > self.aspect or cx + half_w < 0 or cy - half_h > 1 or cy + half_h < 0

    def match_cost(self, box: Box, t_ms: int) -> float | None:
        """Squared standardized distance from the predicted box, or None when implausible."""
        cx, cy, size = box_geometry(box, self.aspect)
        dt = max(0.0, (t_ms - self.t_ms) / 1000)
        (px, *_), (py, *_) = self.axes
        if math.hypot(cx - px, cy - py) > (self.prior.max_speed * dt + 0.5) * self.size:
            return None
        r = (_MEASUREMENT_STD * self.size) ** 2
        confident = (CONFIDENT_STD * self.size) ** 2
        cost = spread = 0.0
        for a, z in zip(self._predicted(t_ms), (cx, cy), strict=True):
            cost += (z - a[0]) ** 2 / (a[2] + r)
            spread += max(0.0, math.log((a[2] + r) / confident))
        if cost > MATCH_GATE:
            return None
        travel = self.prior.speed * max(dt, 0.1)
        jump = max(0.0, math.hypot(cx - px, cy - py) / self.size - JUMP_FREE) / travel
        cost += spread + JUMP_PENALTY * jump * jump
        scale = math.log(size / self.size) / (_SIZE_STD * math.sqrt(1 + dt))
        return cost + scale * scale if abs(scale) <= 3 else None

    def correct(self, box: Box, t_ms: int) -> None:
        cx, cy, size = box_geometry(box, self.aspect)
        r = (_MEASUREMENT_STD * size) ** 2
        axes = []
        for (p, v, pp, pv, vv), z in zip(self._predicted(t_ms), (cx, cy), strict=True):
            k0, k1 = pp / (pp + r), pv / (pp + r)
            residual = z - p
            axes.append((p + k0 * residual, v + k1 * residual, (1 - k0) * pp, (1 - k0) * pv, vv - k1 * pv))
        self.axes = axes
        self.size = size
        self.t_ms = max(self.t_ms, t_ms)


_FORBIDDEN = 1e9


def _hungarian(cost: list[list[float]]) -> list[int]:
    """Minimum-cost perfect assignment of a square matrix; returns the column of each row."""
    n = len(cost)
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    owner = [0] * (n + 1)  # column -> row (1-based), 0 = free
    way = [0] * (n + 1)
    for row in range(1, n + 1):
        owner[0] = row
        col = 0
        best = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while owner[col]:
            used[col] = True
            r, delta, nxt = owner[col], math.inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    reduced = cost[r - 1][j - 1] - u[r] - v[j]
                    if reduced < best[j]:
                        best[j], way[j] = reduced, col
                    if best[j] < delta:
                        delta, nxt = best[j], j
            for j in range(n + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    best[j] -= delta
            col = nxt
        while col:
            prev = way[col]
            owner[col] = owner[prev]
            col = prev
    assignment = [0] * n
    for j in range(1, n + 1):
        assignment[owner[j] - 1] = j - 1
    return assignment


def min_cost_matching(costs: Mapping[tuple[Hashable, Hashable], float]) -> dict[Hashable, Hashable]:
    """Pair rows with columns at the lowest total cost, where leaving both unpaired costs UNMATCHED_COST.

    Only listed (row, column) pairs may be matched. Pairs fall into independent clusters, which keeps
    each solved problem small even when a busy scene has many objects.
    """
    neighbours: dict[tuple[int, Hashable], set[tuple[int, Hashable]]] = {}
    for row, col in costs:
        neighbours.setdefault((0, row), set()).add((1, col))
        neighbours.setdefault((1, col), set()).add((0, row))
    matches: dict[Hashable, Hashable] = {}
    seen: set[tuple[int, Hashable]] = set()
    for start in neighbours:
        if start in seen:
            continue
        cluster, stack = [], [start]
        seen.add(start)
        while stack:
            node = stack.pop()
            cluster.append(node)
            for other in neighbours[node] - seen:
                seen.add(other)
                stack.append(other)
        rows = [key for side, key in cluster if side == 0]
        cols = [key for side, key in cluster if side == 1]
        if len(rows) == 1 and len(cols) == 1:
            if costs[rows[0], cols[0]] < UNMATCHED_COST:
                matches[rows[0]] = cols[0]
            continue
        # Square matrix: real pairs, then a private "unmatched" slot per row and per column.
        size = len(rows) + len(cols)
        half = UNMATCHED_COST / 2
        matrix = [[_FORBIDDEN] * size for _ in range(size)]
        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                matrix[i][j] = costs.get((row, col), _FORBIDDEN)
            matrix[i][len(cols) + i] = half
        for j in range(len(cols)):
            matrix[len(rows) + j][j] = half
            for k in range(len(rows)):
                matrix[len(rows) + j][len(cols) + k] = 0.0
        for i, j in enumerate(_hungarian(matrix)[: len(rows)]):
            if j < len(cols) and matrix[i][j] < _FORBIDDEN:
                matches[rows[i]] = cols[j]
    return matches

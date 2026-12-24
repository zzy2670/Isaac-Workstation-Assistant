"""Eight-connected grid A* on conservative XY bounds in metres."""

import heapq
import math
import numpy as np


class Grid:
    def __init__(self, start, rectangles):
        self.start = np.asarray(start, dtype=float)
        self.bounds = [
            (np.asarray(lo), np.asarray(hi), None, None) for lo, hi in rectangles
        ]

    def xy(self):
        return self.start

    def point_free(self, p):
        p = np.asarray(p)
        return not any(
            np.all(p >= lo) and np.all(p <= hi) for lo, hi, _, _ in self.bounds
        )

    def line_free(self, a, b, resolution=0.025):
        a = np.asarray(a)
        direction = np.asarray(b) - a
        for lo, hi, _, _ in self.bounds:
            enter, leave = 0.0, 1.0
            for axis in range(2):
                if abs(direction[axis]) < 1e-12:
                    if a[axis] < lo[axis] or a[axis] > hi[axis]:
                        enter = 1.0
                        leave = 0.0
                        break
                else:
                    near, far = sorted(
                        [
                            (lo[axis] - a[axis]) / direction[axis],
                            (hi[axis] - a[axis]) / direction[axis],
                        ]
                    )
                    enter = max(enter, near)
                    leave = min(leave, far)
                    if enter > leave:
                        break
            if enter <= leave:
                return False
        return True

    def plan(self, goal, resolution=0.05):
        start = self.xy()
        goal = np.asarray(goal, dtype=float)
        if not self.point_free(start):
            raise RuntimeError(
                "Navigation start overlaps conservative collision envelope; adjust staging dock, not the collision test"
            )
        if not self.point_free(goal):
            raise RuntimeError(
                "Navigation goal overlaps conservative collision envelope"
            )
        lower = np.array([-3.8, -2.8])
        upper = np.array([3.8, 2.8])
        intervals = np.ceil((upper - lower) / resolution).astype(int)
        shape = intervals + 1
        spacing = (upper - lower) / intervals

        def index(p):
            return tuple(np.rint((p - lower) / spacing).astype(int))

        def point(i):
            return lower + np.array(i) * spacing

        if not all(
            np.isfinite(pt).all() and np.all(pt >= lower) and np.all(pt <= upper)
            for pt in (start, goal)
        ):
            raise ValueError("Outside workcell")
        source = index(start)
        target = index(goal)
        blocked = np.zeros(tuple(shape), dtype=bool)
        for lo, hi, _, _ in self.bounds:
            a = np.maximum(0, np.ceil((lo - lower) / spacing - 0.5).astype(int))
            b = np.minimum(
                shape - 1, np.floor((hi - lower) / spacing + 0.5).astype(int)
            )
            if np.all(b >= a):
                blocked[a[0] : b[0] + 1, a[1] : b[1] + 1] = True
        if blocked[source] or blocked[target]:
            raise RuntimeError(
                "Grid start/goal blocked after conservative discretization"
            )
        frontier = [(0.0, source)]
        cost = {source: 0.0}
        previous = {}
        directions = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ]
        while frontier:
            _, current = heapq.heappop(frontier)
            if current == target:
                break
            for dx, dy in directions:
                nxt = (current[0] + dx, current[1] + dy)
                if (
                    not (0 <= nxt[0] < shape[0] and 0 <= nxt[1] < shape[1])
                    or blocked[nxt]
                ):
                    continue
                if (
                    dx
                    and dy
                    and (
                        blocked[current[0] + dx, current[1]]
                        or blocked[current[0], current[1] + dy]
                    )
                ):
                    continue
                proposed = cost[current] + math.hypot(dx, dy)
                if proposed >= cost.get(nxt, float("inf")):
                    continue
                cost[nxt] = proposed
                previous[nxt] = current
                heapq.heappush(frontier, (proposed + math.dist(nxt, target), nxt))
        if target not in cost:
            return None
        route = [target]
        while route[-1] != source:
            route.append(previous[route[-1]])
        raw = [start] + [point(i) for i in reversed(route)][1:-1] + [goal]
        smooth = [raw[0]]
        i = 0
        while i < len(raw) - 1:
            j = len(raw) - 1
            while j > i + 1 and not self.line_free(raw[i], raw[j], resolution):
                j -= 1
            smooth.append(raw[j])
            i = j
        if not all(self.line_free(a, b) for a, b in zip(smooth, smooth[1:])):
            raise RuntimeError("Generated grid path has an invalid continuous segment")
        return [p.tolist() for p in smooth]

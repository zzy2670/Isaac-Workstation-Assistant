"""60 Hz physics with a sample every six ticks, including both endpoints."""

import math


def unit(q):
    n = math.hypot(*q)
    if len(q) != 4 or not math.isfinite(n) or n < 1e-9:
        raise ValueError("Invalid quaternion")
    return tuple(v / n for v in q)


def tilt_deg(quaternion_wxyz):
    _, x, y, _ = unit(quaternion_wxyz)
    return math.degrees(math.acos(max(-1.0, 1 - 2 * (x * x + y * y))))


def stable(rows, valid, *, required_bodies=("object",)):
    tail = rows[-21:]
    if len(tail) != 21 or any(
        b["tick"] - a["tick"] != 6 for a, b in zip(tail, tail[1:])
    ):
        return False
    if not all(all(body in row for body in required_bodies) and valid(row) for row in tail):
        return False
    for body in required_bodies:
        last = tail[-1][body]
        try:
            ref = unit(last["quaternion_wxyz"])
            for row in tail:
                sample = row[body]
                origin = sample["origin"]
                if len(origin) != 3 or not math.dist(origin, last["origin"]) <= 0.005:
                    return False
                q = unit(sample["quaternion_wxyz"])
                if abs(sum(x * y for x, y in zip(ref, q))) < math.cos(0.05 / 2):
                    return False
        except (ValueError, KeyError):
            return False
    return True

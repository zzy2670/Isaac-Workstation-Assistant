"""Bounded PhysX contact observations for the original robot and scene props.

Configure after the scene is loaded and before World.reset(); create the recorder
before stepping and keep it alive until close(). Observations are not task outcomes.
"""

import math

from pxr import PhysxSchema, PhysicsSchemaTools, UsdPhysics, UsdUtils
from omni.physx import get_physx_simulation_interface

_ROBOT = "/World/OfficialRobot"
_PROPS = "/World/Props"
_FINGERS = (_ROBOT + "/panda_leftfinger", _ROBOT + "/panda_rightfinger")
_ALLOWED = (
    _ROBOT,
    _PROPS,
    "/World/Furniture",
    "/World/Room",
    "/World/ObstacleCart",
    "/World/ObstacleChair",
    "/World/ObstacleBlocker",
    "/World/Human",
)


def _under(path, root):
    return path == root or path.startswith(root + "/")


def configure_contact_reporting(stage):
    """Apply zero-threshold reporting to actual robot and prop rigid bodies.

    Returns the configured paths for audit; raises if either finger or the props
    subtree has no reportable rigid body, rather than implying full coverage.
    """
    configured = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if (_under(path, _ROBOT) or _under(path, _PROPS)) and prim.HasAPI(
            UsdPhysics.RigidBodyAPI
        ):
            api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
            if not api or not api.CreateThresholdAttr().Set(0.0):
                raise RuntimeError("Unable to enable contact reporting on " + path)
            configured.append(path)
    missing = [path for path in _FINGERS if path not in configured]
    if missing or not any(_under(path, _PROPS) for path in configured):
        raise RuntimeError(
            "Contact reporting coverage incomplete: missing fingers "
            + str(missing)
            + "; props present="
            + str(any(_under(p, _PROPS) for p in configured))
        )
    return configured


def _is_relevant(a, b):
    # Include prop/furniture and prop/prop for plate support and object contact,
    # plus robot/prop and finger contacts against the listed scene roots.
    if not any(_under(a, root) for root in _ALLOWED) or not any(
        _under(b, root) for root in _ALLOWED
    ):
        return False
    robot = _under(a, _ROBOT) or _under(b, _ROBOT)
    loaded_pair = (
        a.startswith("/World/Props/Banana/") and b.startswith("/World/Props/PlateBlue/")
    ) or (
        b.startswith("/World/Props/Banana/") and a.startswith("/World/Props/PlateBlue/")
    )
    return robot or loaded_pair


def _path(value):
    return str(PhysicsSchemaTools.intToSdfPath(value))


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite contact value")
    return number


def _vec(value):
    return [_number(value[i]) for i in range(3)]


class ContactRecorder:
    """Capture at most max_records relevant headers and their contact points.

    step_getter must return the caller's current integer simulation step. A
    header with no contact points is still retained (e.g. CONTACT_LOST).
    Inspect overflow and errors before interpreting an empty result.
    """

    def __init__(self, stage, step_getter, max_records=10000, max_points=10000):
        if max_records < 1 or max_points < 1:
            raise ValueError("contact limits must be positive")
        self._stage_id = int(UsdUtils.StageCache.Get().GetId(stage).ToLongInt())
        self._step_getter = step_getter
        self.max_records = int(max_records)
        self.max_points = int(max_points)
        self.records = []
        self.point_count = 0
        self.overflow = False
        self.errors = []
        self.callback_count = 0
        self._subscription = (
            get_physx_simulation_interface().subscribe_contact_report_events(
                self._on_contact
            )
        )
        if self._subscription is None:
            raise RuntimeError("Contact report subscription failed")

    def _on_contact(self, headers, data):
        self.callback_count += 1
        try:
            step = int(self._step_getter())
            for h in headers:
                if int(h.stage_id) != self._stage_id:
                    continue
                collider0, collider1 = _path(h.collider0), _path(h.collider1)
                actor0, actor1 = _path(h.actor0), _path(h.actor1)
                # Some collision shapes may be instance paths; actor paths still
                # identify their rigid bodies and are retained in every record.
                if not (
                    _is_relevant(collider0, collider1) or _is_relevant(actor0, actor1)
                ):
                    continue
                if len(self.records) >= self.max_records:
                    self.overflow = True
                    continue
                count, offset = int(h.num_contact_data), int(h.contact_data_offset)
                record = {
                    "step": step,
                    "type": str(h.type),
                    "stage_id": int(h.stage_id),
                    "actor0": actor0,
                    "actor1": actor1,
                    "collider0": collider0,
                    "collider1": collider1,
                    "reported_point_count": count,
                    "points": [],
                }
                for i in range(offset, offset + count):
                    if self.point_count >= self.max_points:
                        self.overflow = True
                        break
                    point = data[i]
                    record["points"].append(
                        {
                            "position": _vec(point.position),
                            "normal": _vec(point.normal),
                            "impulse": _vec(point.impulse),
                            "separation": _number(point.separation),
                            "face_index0": int(point.face_index0),
                            "face_index1": int(point.face_index1),
                        }
                    )
                    self.point_count += 1
                self.records.append(record)
        except Exception as exc:
            # Bounded error storage also prevents a callback failure from looking
            # like a valid zero-contact observation.
            if len(self.errors) < 10:
                self.errors.append(type(exc).__name__ + ": " + str(exc))
            else:
                self.overflow = True

    def snapshot(self):
        return {
            "records": self.records,
            "point_count": self.point_count,
            "filter_scope": "robot contacts against declared scene roots, and banana/blue-plate contacts; unrelated static prop supports omitted",
            "callback_count": self.callback_count,
            "overflow": self.overflow,
            "errors": self.errors,
            "closed": self._subscription is None,
        }

    def close(self):
        # NVIDIA's demo releases the subscription reference to unsubscribe.
        self._subscription = None


class PlateBaseContactMonitor:
    """Bounded contact observations; six latest steps retain raw points.

    A complete callback window is required before an absence is meaningful.
    Normal impulse magnitude uses an absolute dot product: its sign is not
    interpreted as an upward force or as proof of support.
    """

    _BANANA_SEGMENT = "/World/Props/Banana/BananaSegment"
    _PLATE_BASE = "/World/Props/PlateBlue/PlateBlueBase"
    _RECENT_LIMIT = 6
    _POINTS_PER_STEP_LIMIT = 10000

    def __init__(self, stage, step_getter, max_steps=36000):
        if not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self._stage_id = int(UsdUtils.StageCache.Get().GetId(stage).ToLongInt())
        self._step_getter = step_getter
        self.max_steps = max_steps
        self.steps = {}
        self._raw = {}
        self.errors = []
        self.overflow = False
        self.callback_count = 0
        self._last_step = None
        self._subscription = (
            get_physx_simulation_interface().subscribe_contact_report_events(
                self._on_contact
            )
        )
        if self._subscription is None:
            raise RuntimeError("Contact report subscription failed")

    @classmethod
    def _is_pair(cls, a, b):
        def banana(p):
            return p.startswith(cls._BANANA_SEGMENT)

        def plate(p):
            return _under(p, cls._PLATE_BASE)

        return (banana(a) and plate(b)) or (banana(b) and plate(a))

    def _on_contact(self, headers, data):
        self.callback_count += 1
        try:
            step = int(self._step_getter())
            if self._last_step is not None and step < self._last_step:
                raise ValueError("contact callback step moved backwards")
            self._last_step = step
            if step not in self.steps:
                if len(self.steps) >= self.max_steps:
                    self.overflow = True
                    return
                self.steps[step] = {
                    "step": step,
                    "callback_count": 0,
                    "point_count": 0,
                    "max_normal_impulse": 0.0,
                    "min_separation_m": None,
                    "representative": None,
                }
                self._raw[step] = []
                while len(self._raw) > self._RECENT_LIMIT:
                    del self._raw[min(self._raw)]
            aggregate = self.steps[step]
            aggregate["callback_count"] += 1
            for header in headers:
                if int(header.stage_id) != self._stage_id:
                    continue
                a, b = _path(header.collider0), _path(header.collider1)
                if not self._is_pair(a, b):
                    continue
                offset, count = int(header.contact_data_offset), int(
                    header.num_contact_data
                )
                for index in range(offset, offset + count):
                    if len(self._raw[step]) >= self._POINTS_PER_STEP_LIMIT:
                        self.overflow = True
                        return
                    item = data[index]
                    normal, impulse = _vec(item.normal), _vec(item.impulse)
                    separation = _number(item.separation)
                    normal_impulse = abs(sum(x * y for x, y in zip(normal, impulse)))
                    point = {
                        "collider0": a,
                        "collider1": b,
                        "normal": normal,
                        "impulse": impulse,
                        "separation_m": separation,
                        "normal_impulse_abs": normal_impulse,
                    }
                    self._raw[step].append(point)
                    aggregate["point_count"] += 1
                    if (
                        aggregate["representative"] is None
                        or normal_impulse > aggregate["max_normal_impulse"]
                    ):
                        aggregate["max_normal_impulse"] = normal_impulse
                        aggregate["representative"] = point
                    old_min = aggregate["min_separation_m"]
                    aggregate["min_separation_m"] = (
                        separation if old_min is None else min(old_min, separation)
                    )
        except Exception as exc:
            if len(self.errors) < 10:
                self.errors.append(type(exc).__name__ + ": " + str(exc))
            else:
                self.overflow = True

    def recent(self, step, plate_up, window_ticks=6):
        if (
            not isinstance(window_ticks, int)
            or not 1 <= window_ticks <= self._RECENT_LIMIT
        ):
            raise ValueError("window_ticks must be between 1 and 6")
        step = int(step)
        up = _vec(plate_up)
        length = math.sqrt(sum(v * v for v in up))
        if length < 1e-12:
            raise ValueError("plate_up must be nonzero")
        up = [v / length for v in up]
        expected = list(range(step - window_ticks + 1, step + 1))
        available = [s for s in expected if s in self._raw]
        valid = (
            len(available) == len(expected) and not self.errors and not self.overflow
        )
        points = [p for s in available for p in self._raw[s]]
        matched = []
        for point in points:
            normal = point["normal"]
            n = math.sqrt(sum(v * v for v in normal))
            if (
                n
                and abs(sum(x * y for x, y in zip(normal, up))) / n > 0.7
                and point["normal_impulse_abs"] > 1e-8
            ):
                matched.append(point)
        return {
            "valid": bool(valid),
            "contact_observed": bool(valid and matched),
            "matched_point_count": len(matched),
            "point_count": len(points),
            "min_separation_m": min((p["separation_m"] for p in points), default=None),
            "available_steps": available,
            "expected_steps": expected,
        }

    def snapshot(self):
        return {
            "callback_count": self.callback_count,
            "overflow": self.overflow,
            "errors": list(self.errors),
            "max_steps": self.max_steps,
            "steps": list(self.steps.values()),
            "raw_retention_steps": self._RECENT_LIMIT,
            "retained_raw_steps": sorted(self._raw),
            "normal_impulse_convention": "absolute dot(normal, impulse); sign not interpreted",
            "closed": self._subscription is None,
        }

    def close(self):
        self._subscription = None

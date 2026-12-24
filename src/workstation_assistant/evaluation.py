"""Privileged physics-only evaluation; never expose object truth to the model."""

import numpy as np
from .metrics import stable as _stable, tilt_deg
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, Gf
from isaacsim.core.prims import SingleRigidPrim


_NAMES = {"HighlighterYellow": "PenYellow", "HighlighterPink": "PenPink"}
_ALLOWED = {"MugBlue", "MugWhite", "PenYellow", "PenPink", "Banana", "PlateBlue"}
_DT = 1.0 / 60.0


def _rotation(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("Invalid rigid-body quaternion")
    return Rotation.from_quat(q[[1, 2, 3, 0]])


class _Body:
    def __init__(self, runtime, name):
        self.name = _NAMES.get(name, name)
        if self.name not in _ALLOWED:
            raise ValueError("Unsupported original scene object: " + str(name))
        path = "/World/Props/" + self.name
        prim = runtime.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise ValueError("Original scene object missing: " + path)
        self.prim = SingleRigidPrim(path, name="mobile_evaluation_" + self.name)
        self.prim.initialize()
        p, q = self.prim.get_world_pose()
        self.initial = np.asarray(p, dtype=float).copy()
        # Reject stale USD transforms instead of mixing a stale bound with a
        # newer PhysX pose. Scale is allowed and is kept in the bound.
        matrix = UsdGeom.XformCache(0).GetLocalToWorldTransform(prim)
        usd_origin = np.array(matrix.Transform(Gf.Vec3d(0, 0, 0)), dtype=float)
        axes = np.column_stack(
            [
                np.array(matrix.TransformDir(Gf.Vec3d(*axis)), dtype=float)
                for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            ]
        )
        u, _, vt = np.linalg.svd(axes)
        usd_rotation = u @ vt
        if (
            np.linalg.det(usd_rotation) <= 0
            or np.linalg.norm(usd_origin - self.initial) > 0.005
            or (Rotation.from_matrix(usd_rotation).inv() * _rotation(q)).magnitude()
            > 0.05
        ):
            raise RuntimeError(
                "USD world bound and rigid-body pose are not synchronized: " + path
            )
        bound = (
            UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            .ComputeWorldBound(prim)
            .ComputeAlignedRange()
        )
        lo, hi = np.asarray(bound.GetMin(), dtype=float), np.asarray(
            bound.GetMax(), dtype=float
        )
        if not np.isfinite(np.r_[lo, hi]).all() or np.any(lo > hi):
            raise ValueError("Invalid world bound for " + path)
        corners = np.array(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        )
        # World bounds and rigid pose are sampled while the simulation is paused.
        # Scale is already in the world bound; inverse rigid pose retains it.
        self.local_corners = _rotation(q).inv().apply(corners - self.initial)
        self.previous_p = self.initial.copy()
        self.previous_tick = None
        self.held_start = None
        self.verified_lift = False
        self.max_lift = 0.0
        self.discontinuous = False
        self.holding = False

    def read(self, tick, tcp, width, command_observed):
        p, q = self.prim.get_world_pose()
        p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
        points = _rotation(q).apply(self.local_corners) + p
        lo, hi = points.min(axis=0), points.max(axis=0)
        if self.previous_tick is None and np.linalg.norm(p - self.initial) > 0.08:
            self.discontinuous = True
        if self.previous_tick is not None:
            gap = tick - self.previous_tick
            if gap <= 0 or gap > 6 or np.linalg.norm(p - self.previous_p) > 0.08:
                self.discontinuous = True
        self.previous_p, self.previous_tick = p.copy(), tick
        lift = float(p[2] - self.initial[2])
        self.max_lift = max(self.max_lift, lift)
        self.holding = bool(
            command_observed
            and 0.005 < width < 0.075
            and lift > 0.04
            and np.linalg.norm((lo + hi) / 2 - tcp) < 0.12
            and not self.discontinuous
        )
        if self.holding:
            if self.held_start is None:
                self.held_start = tick
            if (tick - self.held_start) * _DT >= 0.5:
                self.verified_lift = True
        else:
            self.held_start = None
        return {
            "origin": p.tolist(),
            "quaternion_wxyz": q.tolist(),
            "bbox_min": lo.tolist(),
            "bbox_max": hi.tolist(),
            "lift_m": lift,
            "holding": self.holding,
            "verified_held_lift": self.verified_lift,
            "discontinuous_motion": self.discontinuous,
        }, points


class MobileObjectEvaluator:
    """Call sample every six physics steps, beginning before any manipulation.

    For assembly_delivery=True, object_name must be PlateBlue and Banana is
    scored independently for the assembly phase and loaded-plate delivery.
    """

    def __init__(
        self,
        runtime,
        bridge,
        object_name,
        assembly_delivery=False,
        preplated_initial=False,
        exact_collision_relation=False,
        contact_monitor=None,
    ):
        self.rt, self.bridge = runtime, bridge
        self.object = _Body(runtime, object_name)
        self.assembly_delivery = bool(assembly_delivery)
        self.preplated_initial = bool(preplated_initial)
        if self.preplated_initial and not self.assembly_delivery:
            raise ValueError("preplated_initial requires assembly_delivery")
        if self.assembly_delivery and self.object.name != "PlateBlue":
            raise ValueError("Assembly delivery scores PlateBlue as the delivered body")
        self.banana = _Body(runtime, "Banana") if self.assembly_delivery else None
        self.exact_collision_relation = bool(exact_collision_relation)
        self.contact_monitor = contact_monitor
        self.relation_observations_valid = True
        self.collision_geometry = None
        self.plate_floor_top = None
        if self.exact_collision_relation:
            if self.banana is None or contact_monitor is None:
                raise ValueError(
                    "Exact plate relation requires banana, plate and actual contact monitor"
                )
            from .banana_plate_geometry import BananaCollisionGeometry

            self.collision_geometry = BananaCollisionGeometry(
                runtime.stage, *self.banana.prim.get_world_pose()
            )
            cache = UsdGeom.XformCache(0)
            body = runtime.stage.GetPrimAtPath("/World/Props/PlateBlue")
            base = runtime.stage.GetPrimAtPath("/World/Props/PlateBlue/PlateBlueBase")
            cylinder = UsdGeom.Cylinder(base)
            if not cylinder or cylinder.GetAxisAttr().Get() != UsdGeom.Tokens.z:
                raise ValueError("Unknown plate floor geometry")
            inverse = cache.GetLocalToWorldTransform(body).GetInverse()
            matrix = cache.GetLocalToWorldTransform(base)
            axis = inverse.TransformDir(matrix.TransformDir(Gf.Vec3d(0, 0, 1)))
            if np.linalg.norm(np.asarray(axis)[:2]) > 1e-7 or axis[2] <= 0:
                raise ValueError("Plate floor is not aligned with its body plane")
            top = inverse.Transform(
                matrix.Transform(
                    Gf.Vec3d(0, 0, float(cylinder.GetHeightAttr().Get()) / 2)
                )
            )
            self.plate_floor_top = float(top[2])
        self.samples = []
        self.assembly_verified = False
        self.initial_relation_valid = False
        self.transport_started = False
        self.loaded_throughout_transport = True
        self.holding = False
        self.lost_after_lift = False

    def sample(self):
        tick = self.bridge.physics_steps
        state = self.bridge.get_robot_state()
        tcp, _ = self.bridge._ee_world()
        tcp = np.asarray(tcp, dtype=float)
        width = float(state.gripper_width)
        command_observed = self.bridge.completed_id > 0
        obj, _ = self.object.read(tick, tcp, width, command_observed)
        lo, hi = np.array(obj["bbox_min"]), np.array(obj["bbox_max"])
        inside = lo[0] >= -1.51 and hi[0] <= -1.19 and lo[1] >= 1.20 and hi[1] <= 1.52
        supported = 0.744 <= lo[2] <= 0.775
        open_gripper = width >= 0.075
        withdrawn = tcp[2] - hi[2] >= 0.06
        upright = self.object.name not in ("MugBlue", "MugWhite") or _rotation(
            obj["quaternion_wxyz"]
        ).apply([0, 0, 1])[2] >= np.cos(np.deg2rad(10))
        row = {
            "tick": tick,
            "object": obj,
            "inside_original_D": bool(inside),
            "upright_within_10_degrees": bool(upright),
            "supported": bool(supported),
            "open": bool(open_gripper),
            "withdrawn": bool(withdrawn),
        }
        if self.banana:
            # A banana carried by the gripped plate is not an independently
            # model-grasped banana in the pre-plated transport case.
            banana, points = self.banana.read(
                tick, tcp, width, command_observed and not self.preplated_initial
            )
            relative = (
                _rotation(obj["quaternion_wxyz"])
                .inv()
                .apply(points - np.asarray(obj["origin"]))
            )
            radial = float(np.max(np.linalg.norm(relative[:, :2], axis=1)))
            bottom = float(relative[:, 2].min())
            # USDA rim centers are at r=.113 m, with radial half-width .007 m.
            # The fully enclosed circle has radius .106 m; the projected AABB
            # corners deliberately overestimate the banana's footprint.
            in_plate = radial <= 0.106 and -0.009 <= bottom <= 0.035
            if self.collision_geometry is not None:
                projection = self.collision_geometry.evaluate(
                    (banana["origin"], banana["quaternion_wxyz"]),
                    (obj["origin"], obj["quaternion_wxyz"]),
                )
                radial = projection["max_radial_m"]
                bottom = projection["bottom_m"]
                contact = self.contact_monitor.recent(
                    tick,
                    _rotation(obj["quaternion_wxyz"]).apply([0.0, 0.0, 1.0]),
                    window_ticks=6,
                )
                if not contact["valid"]:
                    self.relation_observations_valid = False
                in_plate = (
                    radial <= 0.106
                    and self.plate_floor_top - 0.002
                    <= bottom
                    <= self.plate_floor_top + 0.003
                    and contact["contact_observed"]
                )
                row.update(
                    banana_collision_projection=projection,
                    banana_plate_base_contact=contact,
                    banana_relation_observation_valid=contact["valid"],
                )
            row.update(
                banana=banana,
                banana_inside_supported=bool(in_plate),
                banana_radius_m=radial,
                banana_bottom_plate_frame_m=bottom,
                banana_withdrawn=bool(tcp[2] - np.array(banana["bbox_max"])[2] >= 0.06),
            )
        if self.banana:
            if self.preplated_initial and not self.samples:
                self.initial_relation_valid = bool(
                    row["banana_inside_supported"]
                    and not command_observed
                    and np.linalg.norm(np.asarray(obj["origin"]) - self.object.initial)
                    <= 0.005
                    and np.linalg.norm(
                        np.asarray(banana["origin"]) - self.banana.initial
                    )
                    <= 0.005
                )
            if obj["lift_m"] > 0.005:
                self.transport_started = True
            if (
                self.transport_started
                and row.get("banana_relation_observation_valid", True)
                and not row["banana_inside_supported"]
            ):
                self.loaded_throughout_transport = False
        self.samples.append(row)
        if (
            self.banana
            and not self.preplated_initial
            and self.banana.verified_lift
            and not self.banana.discontinuous
        ):
            self.assembly_verified |= _stable(
                self.samples,
                lambda x: x["banana_inside_supported"]
                and x["open"]
                and x["banana_withdrawn"],
                required_bodies=("object", "banana"),
            )
        self.holding = obj["holding"] or bool(self.banana and row["banana"]["holding"])
        delivery_release = inside and supported and open_gripper
        assembly_release = bool(
            self.banana and row["banana_inside_supported"] and open_gripper
        )
        self.lost_after_lift = bool(
            (self.object.verified_lift and not obj["holding"] and not delivery_release)
            or (
                self.banana
                and self.banana.verified_lift
                and not row["banana"]["holding"]
                and not assembly_release
            )
        )
        row.update(holding=self.holding, lost_after_lift=self.lost_after_lift)
        return row

    def result(self):
        stable_d = _stable(
            self.samples,
            lambda x: x["inside_original_D"]
            and x["supported"]
            and x["open"]
            and x["withdrawn"]
            and x["upright_within_10_degrees"]
            and (not self.banana or x["banana_inside_supported"]),
            required_bodies=("object", "banana") if self.assembly_delivery else ("object",),
        )
        valid_motion = (
            not self.object.discontinuous
            and (not self.banana or not self.banana.discontinuous)
            and self.relation_observations_valid
        )
        origin_verified = (
            self.initial_relation_valid
            if self.preplated_initial
            else self.assembly_verified
        )
        loaded = bool(
            self.assembly_delivery
            and origin_verified
            and self.object.verified_lift
            and self.transport_started
            and self.loaded_throughout_transport
            and stable_d
            and valid_motion
        )
        success = (
            loaded
            if self.assembly_delivery
            else bool(self.object.verified_lift and stable_d and valid_motion)
        )
        return {
            "evaluation_type": "mobile original-scene physical evaluation",
            "max_held_cup_tilt_deg": (
                max(
                    (
                        tilt_deg(r["object"]["quaternion_wxyz"])
                        for r in self.samples
                        if r["object"]["holding"]
                    ),
                    default=None,
                )
                if self.object.name.startswith("Mug")
                else None
            ),
            "expected_object": self.object.name,
            "max_lift_m": self.object.max_lift,
            "verified_held_lift": self.object.verified_lift,
            "stable_released_in_original_D_for_two_sim_seconds": stable_d,
            "prepared_fixture": self.preplated_initial,
            "initial_banana_inside_supported": (
                self.initial_relation_valid if self.preplated_initial else None
            ),
            "banana_inside_during_plate_transport": (
                self.loaded_throughout_transport
                if self.transport_started and self.relation_observations_valid
                else None
            ),
            "relation_observations_valid": self.relation_observations_valid,
            "assembly_verified": self.assembly_verified if self.banana else None,
            "loaded_plate_delivered": loaded if self.banana else None,
            "holding": self.holding,
            "lost_after_lift": self.lost_after_lift,
            "success": success,
            "sample_count": len(self.samples),
            "last_state": self.samples[-1] if self.samples else None,
            "criteria": {
                "physics_dt_s": _DT,
                "sample_interval_ticks": 6,
                "minimum_lift_m": 0.04,
                "held_sim_s": 0.5,
                "stable_sim_s": 2.0,
                "full_bbox_inside_original_D": True,
                "max_position_change_m": 0.005,
                "max_orientation_change_rad": 0.05,
                "cup_max_tilt_degrees": 10,
                "plate_inner_lip_radius_m": 0.106,
                "relation_geometry_method": (
                    "15 native collision spheres and observed plate-base contact"
                    if self.exact_collision_relation
                    else "projected whole-banana bounding box"
                ),
                "plate_floor_top_body_m": self.plate_floor_top,
                "contact_scope": (
                    "contact with nonzero normal impulse magnitude; no signed force claim"
                    if self.exact_collision_relation
                    else None
                ),
                "max_floor_penetration_m": (
                    0.002 if self.exact_collision_relation else None
                ),
                "max_floor_gap_m": 0.003 if self.exact_collision_relation else None,
                "no_fixed_base_requirement": True,
            },
        }

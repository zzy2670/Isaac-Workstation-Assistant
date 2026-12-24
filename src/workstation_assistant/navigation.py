"""Classical mapped navigation using the asset's physical planar joints.

Collision-map geometry is privileged simulator input to this low-level planner,
never to the VLM. This is planar-joint actuation, not wheel/traction simulation.
"""

import math, time
from .grid import Grid
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, UsdGeom, UsdPhysics
from isaacsim.core.prims import SingleRigidPrim, RigidPrim
from isaacsim.core.utils.types import ArticulationAction


def valid_bounds(lo, hi):
    return (
        np.isfinite(lo).all()
        and np.isfinite(hi).all()
        and np.max(np.abs(np.r_[lo, hi])) < 100
        and np.all(hi >= lo)
    )


class PlanarNavigator(Grid):
    def __init__(
        self,
        runtime,
        deadline=None,
        frame_sink=None,
        clearance=0.025,
        time_profile="linear",
        target_acceleration_limit=0.15,
    ):
        if time_profile not in ("linear", "quintic"):
            raise ValueError("Unknown navigation time profile")
        if (
            not math.isfinite(target_acceleration_limit)
            or target_acceleration_limit <= 0
        ):
            raise ValueError("Target acceleration limit must be positive and finite")
        self.rt = runtime
        self.deadline = deadline
        self.frame_sink = frame_sink
        self.clearance = clearance
        self.time_profile = time_profile
        self.target_acceleration_limit = float(target_acceleration_limit)
        self.current_target_xy = None
        self.robot = runtime.robot
        self.world = runtime.world
        self.base = runtime.base
        self.indices = np.array(
            [
                self.robot.dof_names.index(n)
                for n in [
                    "dummy_base_prismatic_x_joint",
                    "dummy_base_prismatic_y_joint",
                ]
            ],
            dtype=np.int32,
        )
        self.arm_indices = np.array(
            [self.robot.dof_names.index("panda_joint" + str(i)) for i in range(1, 8)],
            dtype=np.int32,
        )
        self.root = SingleRigidPrim(
            "/World/OfficialRobot/world", name="navigation_fixed_root"
        )
        self.root.initialize()
        _, q = self.root.get_world_pose()
        self.axes = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()[:2, :2]
        self.zero_q = self.robot.get_joint_positions()[self.indices].copy()
        self.zero_xy = self.xy()
        self.arm_reference = self.robot.get_joint_positions()[self.arm_indices].copy()
        self.trajectory = []
        self.ticks = 0
        self.bounds = []
        self.map_metadata = {}
        self.checking_collision = False
        self.actual_view = None
        self.local_corners = None
        self.static_obstacles = []
        self.physics_hook = None

    def xy(self):
        return np.asarray(self.base.get_world_pose()[0][:2], dtype=float)

    def stop(self):
        q = self.robot.get_joint_positions()[self.indices].copy()
        self.robot.apply_action(
            ArticulationAction(
                joint_positions=q,
                joint_velocities=np.zeros(2),
                joint_indices=self.indices,
            )
        )

    def _step(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.stop()
            raise TimeoutError("Task reached 300-second deadline during navigation")
        render = self.frame_sink is not None and self.ticks % 6 == 0
        previous = self.xy()
        self.world.step(render=render)
        self.ticks += 1
        if self.physics_hook is not None:
            self.physics_hook()
        xy = self.xy()
        arm_error = float(
            np.max(
                np.abs(
                    self.robot.get_joint_positions()[self.arm_indices]
                    - self.arm_reference
                )
            )
        )
        self.trajectory.append(
            {
                "tick": self.ticks,
                "observed_ns": time.monotonic_ns(),
                "xy": xy.tolist(),
                "commanded_xy": (
                    None
                    if self.current_target_xy is None
                    else self.current_target_xy.tolist()
                ),
                "arm_joint_deviation_rad": arm_error,
            }
        )
        if arm_error > 0.025:
            self.stop()
            raise RuntimeError("Arm left the measured navigation envelope")
        if self.checking_collision and not self.point_free(xy):
            self.stop()
            raise RuntimeError(
                "Measured robot pose entered the conservative collision envelope"
            )
        if self.checking_collision and not self.line_free(previous, xy):
            self.stop()
            raise RuntimeError(
                "Measured feedback segment crosses a forbidden map rectangle"
            )
        if self.checking_collision:
            self.check_actual_geometry()
        if render:
            self.frame_sink()

    def move_to(self, target, speed=0.30, check_map=False):
        self.checking_collision = check_map
        target = np.asarray(target, dtype=float)
        start = self.xy()
        if check_map and not self.line_free(start, target):
            self.stop()
            raise RuntimeError(
                "Actual segment start to requested waypoint is not collision-free"
            )
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Speed must be positive and finite")
        length = float(np.linalg.norm(target - start))
        if not math.isfinite(length):
            raise ValueError("Target must be finite")
        if self.time_profile == "quintic":
            dt = float(self.world.get_physics_dt())
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("Physics timestep must be positive and finite")
            requested_duration = max(
                1.875 * length / speed,
                math.sqrt(5.773503 * length / self.target_acceleration_limit),
                0.4,
            )
            n = max(1, int(math.ceil(requested_duration / dt)))
            duration = n * dt
            fractions = (
                10 * u**3 - 15 * u**4 + 6 * u**5 for u in np.linspace(0, 1, n + 1)[1:]
            )
            peak_speed = 1.875 * length / duration
            peak_acceleration = (10 / math.sqrt(3)) * length / duration**2
        else:
            n = max(1, int(math.ceil(length / speed * 60)))
            dt = float(self.world.get_physics_dt())
            duration = n * dt
            requested_duration = length / speed
            fractions = np.linspace(0, 1, n + 1)[1:]
            peak_speed = length / duration if duration > 0 else None
            peak_acceleration = None
        for f in fractions:
            point = start + (target - start) * f
            if check_map and not self.point_free(point):
                collisions = [
                    {
                        "obstacle": op,
                        "robot_link": lp,
                        "min": lo.tolist(),
                        "max": hi.tolist(),
                    }
                    for lo, hi, op, lp in self.bounds
                    if np.all(point >= lo) and np.all(point <= hi)
                ]
                self.stop()
                raise RuntimeError(
                    "Navigation target intersects measured collision envelope: "
                    + str(
                        {
                            "target": point.tolist(),
                            "actual": self.xy().tolist(),
                            "collisions": collisions,
                        }
                    )
                )
            q = self.zero_q + np.linalg.solve(self.axes, point - self.zero_xy)
            self.current_target_xy = point.copy()
            self.robot.apply_action(
                ArticulationAction(joint_positions=q, joint_indices=self.indices)
            )
            self._step()
        stable = 0
        for _ in range(240):
            self._step()
            err = float(np.linalg.norm(self.xy() - target))
            velocity = float(
                np.linalg.norm(self.robot.get_joint_velocities()[self.indices])
            )
            stable = stable + 1 if err < 0.012 and velocity < 0.025 else 0
            if stable >= 12:
                break
        error = float(np.linalg.norm(self.xy() - target))
        if stable < 12:
            self.stop()
            raise RuntimeError(
                f"Base motion blocked/unsettled: target {target.tolist()}, actual {self.xy().tolist()}, error {error:.4f} m"
            )
        self.checking_collision = False
        self.current_target_xy = None
        return {
            "target": target.tolist(),
            "actual": self.xy().tolist(),
            "error_m": error,
            "target_profile": self.time_profile,
            "target_requested_duration_s": requested_duration,
            "target_duration_s": duration,
            "target_physics_dt_s": dt,
            "target_steps": n,
            "target_speed_limit_m_s": float(speed),
            "target_acceleration_limit_m_s2": (
                self.target_acceleration_limit
                if self.time_profile == "quintic"
                else None
            ),
            "target_profile_peak_speed_m_s": peak_speed,
            "target_profile_peak_acceleration_m_s2": peak_acceleration,
            "target_limits_scope": "commanded trajectory, not measured body motion",
        }

    def build_map(self, excluded_props=()):
        for _ in range(8):
            self._step()
        cache = UsdGeom.BBoxCache(
            0,
            [
                UsdGeom.Tokens.default_,
                UsdGeom.Tokens.render,
                UsdGeom.Tokens.proxy,
                UsdGeom.Tokens.guide,
            ],
            False,
            True,
        )
        origin = np.r_[self.xy(), 0.0]
        stage = self.rt.stage
        prims = list(stage.Traverse())
        carried = ["/World/Props/" + name for name in excluded_props]
        for path in carried:
            if not stage.GetPrimAtPath(path):
                raise RuntimeError("Missing carried prop: " + path)

        def under(path, root):
            return path == root or path.startswith(root + "/")

        moving_roots = ["/World/OfficialRobot"] + carried
        colliders = []
        skipped_empty = []
        for prim in prims:
            path = str(prim.GetPath())
            if not any(under(path, root) for root in moving_roots) or not prim.HasAPI(
                UsdPhysics.CollisionAPI
            ):
                continue
            if prim.GetAttribute("physics:collisionEnabled").Get() is False:
                continue
            body = prim
            while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if not body or not any(
                under(str(body.GetPath()), root) for root in moving_roots
            ):
                raise RuntimeError(
                    "Moving collision geometry has no rigid-body owner: " + path
                )
            if any(
                child.HasAPI(UsdPhysics.RigidBodyAPI)
                and under(str(child.GetPath()), path)
                and child != prim
                for child in prims
            ):
                raise RuntimeError(
                    "Collision geometry contains a separate rigid body: " + path
                )
            bbox = cache.ComputeWorldBound(prim)
            r = bbox.GetRange()
            lo = np.asarray(r.GetMin(), dtype=float)
            hi = np.asarray(r.GetMax(), dtype=float)
            if not valid_bounds(lo, hi):
                raise RuntimeError(
                    "Moving collision geometry has invalid bounds: " + path
                )
            matrix = bbox.GetMatrix()
            corners = np.array(
                [
                    list(matrix.Transform(Gf.Vec3d(float(x), float(y), float(z))))
                    for x in (lo[0], hi[0])
                    for y in (lo[1], hi[1])
                    for z in (lo[2], hi[2])
                ]
            )
            if not valid_bounds(corners.min(axis=0), corners.max(axis=0)):
                raise RuntimeError(
                    "Moving collision geometry has invalid world bounds: " + path
                )
            colliders.append((path, str(body.GetPath()), corners))
        if not colliders:
            raise RuntimeError("No moving collision geometry found")
        for root in moving_roots:
            if not any(under(path, root) for path, _, _ in colliders):
                raise RuntimeError(
                    "No collision geometry found for moving root: " + root
                )
        body_paths = sorted({body for _, body, _ in colliders})
        self.actual_view = RigidPrim(
            prim_paths_expr=body_paths,
            name="navigation_actual_link_poses",
            reset_xform_properties=False,
        )
        self.actual_view.initialize()
        self.actual_paths = list(self.actual_view.prim_paths)
        if set(self.actual_paths) != set(body_paths):
            raise RuntimeError("Rigid-body pose view does not cover collision geometry")
        positions, quats = self.actual_view.get_world_poses()
        positions = np.asarray(positions, dtype=float)
        quats = np.asarray(quats, dtype=float)
        if (
            positions.shape != (len(body_paths), 3)
            or quats.shape != (len(body_paths), 4)
            or not np.isfinite(positions).all()
            or not np.isfinite(quats).all()
            or np.any(np.linalg.norm(quats, axis=1) < 1e-8)
        ):
            raise RuntimeError("Invalid initial rigid-body poses")
        rotations = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()
        for i, path in enumerate(self.actual_paths):
            transform = UsdGeom.Xformable(
                stage.GetPrimAtPath(path)
            ).ComputeLocalToWorldTransform(0)
            usd_position = np.asarray(transform.ExtractTranslation(), dtype=float)
            usd_quat = transform.RemoveScaleShear().ExtractRotationQuat()
            usd_orientation = np.array(
                [usd_quat.GetReal(), *usd_quat.GetImaginary()], dtype=float
            )
            usd_orientation /= np.linalg.norm(usd_orientation)
            physics_orientation = quats[i] / np.linalg.norm(quats[i])
            if (
                not np.allclose(usd_position, positions[i], atol=0.001, rtol=0)
                or abs(np.dot(usd_orientation, physics_orientation)) < 1 - 1e-5
            ):
                raise RuntimeError(
                    "USD and physics poses are not synchronized: " + path
                )
        body_index = {path: i for i, path in enumerate(self.actual_paths)}
        self.collider_paths = []
        self.collider_body_indices = []
        self.local_corners = []
        links = []
        for path, body, world_corners in colliders:
            i = body_index[body]
            local = (world_corners - positions[i]) @ rotations[i]
            restored = local @ rotations[i].T + positions[i]
            if not np.allclose(restored, world_corners, atol=1e-6, rtol=0):
                raise RuntimeError("Collision bound pose round-trip failed: " + path)
            self.collider_paths.append(path)
            self.collider_body_indices.append(i)
            self.local_corners.append(local)
            links.append(
                (
                    path,
                    world_corners.min(axis=0) - origin,
                    world_corners.max(axis=0) - origin,
                )
            )
        self.collider_body_indices = np.asarray(self.collider_body_indices, dtype=int)
        self.local_corners = np.asarray(self.local_corners)
        obstacles = []

        def append(prim):
            if not prim or not prim.IsActive():
                return
            b = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lo = np.array(b.GetMin())
            hi = np.array(b.GetMax())
            if valid_bounds(lo, hi) and hi[2] > 0.02:
                obstacles.append((str(prim.GetPath()), lo, hi))
            elif not valid_bounds(lo, hi):
                if prim.HasAPI(UsdPhysics.CollisionAPI) or any(
                    child.HasAPI(UsdPhysics.CollisionAPI)
                    for child in prims
                    if under(str(child.GetPath()), str(prim.GetPath()))
                ):
                    raise RuntimeError(
                        "Active collision obstacle has invalid bounds: "
                        + str(prim.GetPath())
                    )
                skipped_empty.append(str(prim.GetPath()))

        for name in ["ObstacleCart", "ObstacleChair", "ObstacleBlocker", "Human"]:
            append(stage.GetPrimAtPath("/World/" + name))
        for prim in prims:
            path = str(prim.GetPath())
            if path.startswith(("/World/Furniture/", "/World/Room/")) and prim.HasAPI(
                UsdPhysics.CollisionAPI
            ):
                append(prim)
        props = stage.GetPrimAtPath("/World/Props")
        for prim in props.GetChildren():
            if prim.GetName() not in excluded_props:
                append(prim)
        covered = [p for p, _, _ in obstacles] + moving_roots
        for prim in prims:
            path = str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.CollisionAPI) and not any(
                under(path, p) for p in covered
            ):
                if prim.GetAttribute("physics:collisionEnabled").Get() is not False:
                    append(prim)
        self.static_obstacles = obstacles
        self.bounds = []
        for op, olo, ohi in obstacles:
            for lp, llo, lhi in links:
                if lhi[2] + self.clearance < olo[2] or llo[2] - self.clearance > ohi[2]:
                    continue
                low = olo[:2] - lhi[:2] - self.clearance
                high = ohi[:2] - llo[:2] + self.clearance
                self.bounds.append((low, high, op, lp))
        self.map_metadata = {
            "collision_source": "native USD collision bounds and measured rigid-body poses",
            "clearance_m": self.clearance,
            "robot_links": len(body_paths),
            "moving_colliders": len(links),
            "obstacles": len(obstacles),
            "forbidden_rectangles": len(self.bounds),
            "carried_props": list(excluded_props),
            "excluded_carried_props": list(excluded_props),
            "skipped_empty_noncollision_prims": skipped_empty,
            "geometry_check_scope": "moving collision AABBs against static obstacle bounds at each recorded navigation step; not a contact-force measurement",
            "robot_link_envelopes": [
                {
                    "path": p,
                    "min_relative_xy_world_z": lo.tolist(),
                    "max_relative_xy_world_z": hi.tolist(),
                }
                for p, lo, hi in links
            ],
            "obstacle_bounds": [
                {"path": p, "min": lo.tolist(), "max": hi.tolist()}
                for p, lo, hi in obstacles
            ],
            "forbidden_rectangles_data": [
                {
                    "min": lo.tolist(),
                    "max": hi.tolist(),
                    "obstacle": op,
                    "robot_link": lp,
                }
                for lo, hi, op, lp in self.bounds
            ],
        }
        return self.map_metadata

    def check_actual_geometry(self):
        if self.actual_view is None:
            return
        positions, quats = self.actual_view.get_world_poses()
        positions = np.asarray(positions, dtype=float)
        quats = np.asarray(quats, dtype=float)
        if (
            positions.shape != (len(self.actual_paths), 3)
            or quats.shape != (len(self.actual_paths), 4)
            or not np.isfinite(positions).all()
            or not np.isfinite(quats).all()
            or np.any(np.linalg.norm(quats, axis=1) < 1e-8)
        ):
            self.stop()
            raise RuntimeError("Invalid moving rigid-body poses")
        rotations = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()[
            self.collider_body_indices
        ]
        points = (
            np.einsum("nij,nkj->nki", rotations, self.local_corners)
            + positions[self.collider_body_indices, None, :]
        )
        low = points.min(axis=1)
        high = points.max(axis=1)
        for op, olo, ohi in self.static_obstacles:
            hit = np.all(high >= olo - 0.008, axis=1) & np.all(
                low <= ohi + 0.008, axis=1
            )
            if hit.any():
                indices = np.flatnonzero(hit)
                details = [
                    {
                        "collider": self.collider_paths[i],
                        "min": low[i].tolist(),
                        "max": high[i].tolist(),
                    }
                    for i in indices
                ]
                self.stop()
                raise RuntimeError(
                    "Actual moving collision bounds approach obstacle: "
                    + str(
                        {
                            "obstacle": op,
                            "obstacle_min": olo.tolist(),
                            "obstacle_max": ohi.tolist(),
                            "links": details,
                        }
                    )
                )

    def follow(self, route, speed=0.30):
        results = []
        for point in route[1:]:
            results.append(self.move_to(point, speed, check_map=True))
        return results


class HumanPaceNavigator(PlanarNavigator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.current_target_velocity_xy = None

    def _step(self):
        super()._step()
        if self.trajectory:
            row = self.trajectory[-1]
            row["target_velocity_xy"] = (
                None
                if self.current_target_velocity_xy is None
                else self.current_target_velocity_xy.tolist()
            )
            row["tracking_error_m"] = (
                None
                if self.current_target_xy is None
                else float(
                    np.linalg.norm(np.asarray(row["xy"]) - self.current_target_xy)
                )
            )

    def follow_continuous(
        self, route, speed=0.8, acceleration=1.0, corner_distance=0.22
    ):
        points = [np.asarray(p, dtype=float) for p in route]
        if not points:
            raise ValueError("Route has no points")
        points[0] = self.xy().copy()
        if not all(
            math.isfinite(v) and v > 0 for v in (speed, acceleration, corner_distance)
        ):
            raise ValueError("Positive speed and acceleration required")

        def dense_line(a, b):
            return list(
                np.linspace(
                    a, b, max(3, int(np.ceil(np.linalg.norm(b - a) / 0.004)) + 1)
                )[1:]
            )

        dense = [points[0]]
        stop_indices = [0]
        corners = []
        for i in range(1, len(points) - 1):
            a, b, c = points[i - 1], points[i], points[i + 1]
            left, right = np.linalg.norm(b - a), np.linalg.norm(c - b)
            if min(left, right) < 1e-8:
                continue
            d = min(corner_distance, left / 3, right / 3)
            accepted = None
            for _ in range(6):
                entry = b + (a - b) * (d / left)
                exit = b + (c - b) * (d / right)
                n = max(12, int(np.ceil(2 * d / 0.004)))
                u = np.linspace(0, 1, n + 1)
                curve = (
                    (1 - u[:, None]) ** 2 * entry
                    + 2 * (1 - u[:, None]) * u[:, None] * b
                    + u[:, None] ** 2 * exit
                )
                candidate = [dense[-1]] + dense_line(dense[-1], entry) + list(curve[1:])
                if all(self.line_free(x, y) for x, y in zip(candidate, candidate[1:])):
                    accepted = candidate[1:]
                    break
                d *= 0.5
            if accepted:
                dense.extend(accepted)
                corners.append(
                    {"vertex": b.tolist(), "rounded": True, "cut_distance_m": d}
                )
            else:
                dense.extend(dense_line(dense[-1], b))
                stop_indices.append(len(dense) - 1)
                corners.append(
                    {
                        "vertex": b.tolist(),
                        "rounded": False,
                        "reason": "no collision-free fillet",
                    }
                )
        dense.extend(dense_line(dense[-1], points[-1]))
        stop_indices.append(len(dense) - 1)
        path = np.asarray(dense)
        ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
        keep = np.r_[True, ds > 1e-8]
        if not keep.all():
            # Safe corners can coincide only for collinear/short segments.
            old_stop = {tuple(path[i]) for i in stop_indices}
            path = path[keep]
            stop_indices = [i for i, p in enumerate(path) if tuple(p) in old_stop]
        ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
        distance = np.r_[0.0, np.cumsum(ds)]
        if not len(ds):
            return {
                "target": points[-1].tolist(),
                "actual": self.xy().tolist(),
                "error_m": 0.0,
                "continuous": True,
            }
        tangent = np.diff(path, axis=0) / ds[:, None]
        curvature = np.zeros(len(path))
        curvature[1:-1] = np.linalg.norm(np.diff(tangent, axis=0), axis=1) / np.maximum(
            (ds[:-1] + ds[1:]) / 2, 1e-9
        )
        # Orthogonal tangential/lateral budgets jointly stay below total target a.
        budget = 0.7 * float(acceleration)
        limits = np.minimum(
            float(speed), np.sqrt(budget / np.maximum(curvature, 1e-12))
        )
        limits[stop_indices] = 0.0
        v = limits.copy()
        for i in range(1, len(v)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * budget * ds[i - 1]))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * budget * ds[i]))
        segment_time = 2 * ds / np.maximum(v[:-1] + v[1:], 1e-10)
        timeline = np.r_[0.0, np.cumsum(segment_time)]
        total = float(timeline[-1])
        dt = float(self.world.get_physics_dt())
        n = max(1, int(math.ceil(total / dt)))
        self.checking_collision = True
        start_tick = self.ticks
        started = time.monotonic()
        for t in np.linspace(0, total, n + 1)[1:]:
            idx = min(int(np.searchsorted(timeline, t, side="right") - 1), len(ds) - 1)
            local = t - timeline[idx]
            at = (v[idx + 1] - v[idx]) / segment_time[idx]
            covered = np.clip(v[idx] * local + 0.5 * at * local**2, 0, ds[idx])
            f = covered / ds[idx]
            point = path[idx] + f * (path[idx + 1] - path[idx])
            if not self.point_free(point):
                self.stop()
                raise RuntimeError("Continuous target intersects collision envelope")
            q = self.zero_q + np.linalg.solve(self.axes, point - self.zero_xy)
            target_v = tangent[idx] * max(0.0, v[idx] + at * local) * (total / (n * dt))
            self.current_target_xy = point.copy()
            self.current_target_velocity_xy = target_v.copy()
            qv = np.linalg.solve(self.axes, target_v)
            self.robot.apply_action(
                ArticulationAction(
                    joint_positions=q, joint_velocities=qv, joint_indices=self.indices
                )
            )
            self._step()
        target = points[-1]
        stable = 0
        for _ in range(240):
            self._step()
            error = float(np.linalg.norm(self.xy() - target))
            velocity = float(
                np.linalg.norm(self.robot.get_joint_velocities()[self.indices])
            )
            stable = stable + 1 if error < 0.012 and velocity < 0.025 else 0
            if stable >= 12:
                break
        error = float(np.linalg.norm(self.xy() - target))
        if stable < 12:
            self.stop()
            raise RuntimeError("Continuous-route endpoint did not settle")
        self.current_target_xy = None
        self.current_target_velocity_xy = None
        self.checking_collision = False
        return {
            "continuous": True,
            "target": target.tolist(),
            "actual": self.xy().tolist(),
            "error_m": error,
            "path_m": float(distance[-1]),
            "planned_time_s": total,
            "actual_sim_time_s": (self.ticks - start_tick) * dt,
            "wall_s": time.monotonic() - started,
            "requested_speed_m_s": speed,
            "requested_acceleration_m_s2": acceleration,
            "planned_peak_speed_m_s": float(v.max()),
            "corners": corners,
            "interior_full_stops": len(stop_indices) - 2,
            "timing_scope": "whole-route arc-length forward/backward acceleration timing; native position+velocity feedforward; end settles once",
            "dense_path_xy": path.tolist(),
            "speed_profile_m_s": v.tolist(),
        }

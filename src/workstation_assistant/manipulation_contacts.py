"""Fixed-mount filtering, handle-contact evidence and staged plate manipulation."""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time
import traceback

import numpy as np

_BASE = "/World/OfficialRobot/base_link"
_PANDA = "/World/OfficialRobot/panda_link0"
_ROOT = "/World/OfficialRobot"


def _collision_states(stage, root_path):
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(root_path)
    if not root or not root.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError("Missing rigid body: " + root_path)
    states = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
            if attr.ValueMightBeTimeVarying() or attr.Get() is not True:
                raise RuntimeError("Collider is disabled or time-varying: " + str(prim.GetPath()))
            states.append({"path": str(prim.GetPath()), "collision_enabled": True})
    if not states:
        raise RuntimeError("No collision shapes found under " + root_path)
    return states


def _fixed_path(stage):
    from pxr import UsdPhysics

    graph = {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not (path == _ROOT or path.startswith(_ROOT + "/")) or not prim.IsA(
            UsdPhysics.FixedJoint
        ):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        enabled = joint.GetJointEnabledAttr()
        if enabled.ValueMightBeTimeVarying() or enabled.Get() is not True:
            continue
        body0 = joint.GetBody0Rel().GetTargets()
        body1 = joint.GetBody1Rel().GetTargets()
        if len(body0) != 1 or len(body1) != 1:
            continue
        a, b = str(body0[0]), str(body1[0])
        # A graph edge is valid only for two actual rigid bodies in this robot.
        if any(
            not (
                x.startswith(_ROOT + "/")
                and stage.GetPrimAtPath(x)
                and stage.GetPrimAtPath(x).HasAPI(UsdPhysics.RigidBodyAPI)
            )
            for x in (a, b)
        ):
            continue
        proof = {"joint": path, "body0": a, "body1": b, "joint_enabled": True}
        graph.setdefault(a, []).append((b, proof))
        graph.setdefault(b, []).append((a, proof))
    queue = deque([(_BASE, [])])
    visited = {_BASE}
    while queue:
        body, joints = queue.popleft()
        if body == _PANDA:
            return joints
        for neighbour, proof in graph.get(body, []):
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append((neighbour, joints + [proof]))
    raise RuntimeError(
        "No enabled, time-invariant fixed-joint path connects the measured mount pair"
    )


def configure_fixed_mount_filter(stage):
    """Add one body-pair filter after proving fixed connectivity and colliders.

    Run before physics initialization/reset. Existing filtered-pair targets are
    preserved. The returned evidence records the joint chain and collider flags.
    """
    from pxr import Sdf, UsdPhysics

    before = {path: _collision_states(stage, path) for path in (_BASE, _PANDA)}
    joints = _fixed_path(stage)
    base = stage.GetPrimAtPath(_BASE)
    api = UsdPhysics.FilteredPairsAPI.Apply(base)
    if not api:
        raise RuntimeError("Could not apply FilteredPairsAPI to " + _BASE)
    rel = api.CreateFilteredPairsRel()
    previous = [str(p) for p in rel.GetTargets()]
    target = Sdf.Path(_PANDA)
    if target not in rel.GetTargets() and not rel.AddTarget(target):
        raise RuntimeError("Could not add mount pair filter")
    targets = [str(p) for p in rel.GetTargets()]
    if _PANDA not in targets or not set(previous).issubset(targets):
        raise RuntimeError("Filtered-pair relationship did not preserve its targets")
    after = {path: _collision_states(stage, path) for path in (_BASE, _PANDA)}
    if before != after:
        raise RuntimeError("Collider states changed while adding the mount pair filter")
    return {
        "filtered_body0": _BASE,
        "filtered_body1": _PANDA,
        "fixed_joint_path": joints,
        "colliders": after,
        "previous_targets": previous,
        "current_targets": targets,
    }


def banana_placement_target(plate_xyz, banana_xyz, tcp_xyz):
    """Compensate for the observed grasp offset using world-frame metres."""
    points = np.asarray([plate_xyz, banana_xyz, tcp_xyz], dtype=float)
    if points.shape != (3, 3) or not np.isfinite(points).all():
        raise ValueError("Expected three finite world positions")
    plate, banana, tcp = points
    return plate + [-0.075, 0.0, 0.0205] - (banana - tcp)


class HandleContactRecorder:
    """Subscribe after SimulationApp starts and retain only robot–mug contacts."""

    def __init__(self, stage, step_getter):
        from .contact_diagnostics import ContactRecorder, _path

        class MugRecorder(ContactRecorder):
            def _on_contact(self, headers, data):
                selected = []
                for header in headers:
                    a, b = _path(header.actor0), _path(header.actor1)
                    if b.startswith(_ROOT + "/"):
                        a, b = b, a
                    if a.startswith(_ROOT + "/") and b == "/World/Props/MugBlue":
                        selected.append(header)
                super()._on_contact(selected, data)

        self.recorder = MugRecorder(stage, step_getter, max_records=100000, max_points=500000)

    def snapshot(self):
        return self.recorder.snapshot()

    def close(self):
        self.recorder.close()

    def evidence(self, states, initial_z):
        return handle_evidence(self.snapshot(), states, initial_z)


def handle_evidence(snapshot, states, initial_z):
    """Require 18 consecutive held ticks, 95% route coverage and no body contact."""
    fingers = (_ROOT + "/panda_leftfinger", _ROOT + "/panda_rightfinger")
    held = {
        x["tick"]
        for x in states
        if x["object"]["origin"][2] - initial_z > 0.04 and x.get("holding")
    }
    transport = {x["tick"] for x in states if x["phase"] == "loaded_room_transport"}
    contacts = {}
    body = []
    handle_prims = set()
    for r in snapshot["records"]:
        points = [p for p in r["points"] if np.linalg.norm(p["impulse"]) > 1e-10]
        if not points:
            continue
        finger = r["actor0"] if r["actor0"].startswith("/World/OfficialRobot/") else r["actor1"]
        other = (
            r["collider1"] if r["actor0"].startswith("/World/OfficialRobot/") else r["collider0"]
        )
        if "/MugBlueHandle" in other:
            contacts.setdefault(r["step"], set()).add(finger)
            handle_prims.add(other)
        elif r["step"] in held:
            body.append(
                {"tick": r["step"], "finger": finger, "collider": other, "point_count": len(points)}
            )
    both = {t for t, f in contacts.items() if all(p in f for p in fingers)}
    ordered = sorted(held & both)
    longest = run = 0
    prior = None
    for t in ordered:
        run = run + 1 if prior is not None and t == prior + 1 else 1
        longest = max(longest, run)
        prior = t
    coverage = len(transport & both) / len(transport) if transport else None
    return {
        "target": "original MugBlueHandle0..11 collision spheres; unchanged body collisions",
        "actual_handle_colliders": sorted(handle_prims),
        "held_ticks": len(held),
        "both_fingers_handle_held_ticks": len(held & both),
        "longest_both_handle_hold_sim_s": longest / 60,
        "transport_ticks": len(transport),
        "transport_both_handle_contact_fraction": coverage,
        "cup_body_contact_while_held": body,
        "callback_count": snapshot["callback_count"],
        "overflow": snapshot["overflow"],
        "errors": snapshot["errors"],
        "passed": bool(
            longest >= 18
            and coverage is not None
            and coverage >= 0.95
            and not body
            and not snapshot["overflow"]
            and not snapshot["errors"]
        ),
    }


@dataclass(frozen=True)
class PlateProbe:
    rim_y: float = 1.695
    approach_z: float = 0.92
    grasp_z: float = 0.77037
    stiffness: float = 1000.0
    filter_fixed_mount: bool = True
    center_loaded: bool = True
    exact_relation: bool = True
    loaded_x_offset: float = -0.075
    smooth: bool = True
    short_base_check: bool = False
    arm_speed: float = 0.04
    angular_speed: float = 0.1
    approach_speed: float | None = None


def run_plate_probe(scene, out, args=PlateProbe()):
    """Run one prepared-load plate probe in a fresh Isaac Sim process.

    For T3 the episode runner first assembles the load using banana_placement_target.
    This isolated probe starts with a loaded plate to measure the finger drives.
    """
    out = Path(out)
    out.mkdir(parents=True)
    start = time.monotonic()
    deadline = start + 300
    summary = {
        "evidence_type": "truth_directed_one_contact_gain_engineering_trial",
        "formal_attempt": False,
        "model_calls": 0,
        "prepared_fixture": True,
        "requested_finger_stiffness": args.stiffness,
        "steps": [],
        "success": False,
    }
    summary["truth_directed_contact_xyz"] = [2.15, args.rim_y, args.grasp_z]
    summary["truth_directed_approach_xyz"] = [2.15, args.rim_y, args.approach_z]
    summary["requested_cartesian_speed_m_s"] = args.arm_speed
    summary["requested_cartesian_angular_speed_rad_s"] = args.angular_speed
    summary["physics_dt_s"] = 1 / 60
    summary["parameters"] = vars(args)
    app = rt = bridge = writer = evaluator = contacts = monitor = None
    samples = []
    try:
        from isaacsim import SimulationApp

        app = SimulationApp(
            {"headless": True, "renderer": "RayTracedLighting", "width": 640, "height": 480}
        )
        import cv2
        from pxr import UsdPhysics
        from isaacsim.core.prims import SingleRigidPrim
        from .scene_runtime import SceneRuntime
        from .bridge import IsaacSceneBridge
        from .evaluation import MobileObjectEvaluator
        from .contact_diagnostics import ContactRecorder, PlateBaseContactMonitor
        from .banana_plate_geometry import BananaCollisionGeometry

        rt = SceneRuntime(
            app,
            Path(scene),
            dock=(2.3, 1.12),
            plated_initial=True,
            contact_reports=True,
            filter_fixed_mount_overlap=args.filter_fixed_mount,
            preplated_centered=args.center_loaded,
            preplated_x_offset_m=args.loaded_x_offset,
        )
        rt.deadline = deadline
        if time.monotonic() >= deadline:
            raise TimeoutError("Deadline exceeded during scene setup")
        drives = []
        for prim in rt.stage.Traverse():
            path = str(prim.GetPath())
            if (
                path.startswith("/World/OfficialRobot/")
                and "finger" in path
                and prim.IsA(UsdPhysics.Joint)
            ):
                drive = UsdPhysics.DriveAPI.Get(prim, "linear")
                if drive:
                    before = {
                        "stiffness": drive.GetStiffnessAttr().Get(),
                        "damping": drive.GetDampingAttr().Get(),
                        "max_force": drive.GetMaxForceAttr().Get(),
                    }
                    drive.CreateStiffnessAttr(args.stiffness)
                    drive.CreateDampingAttr(100.0)
                    drive.CreateMaxForceAttr(40.0)
                    after = {
                        "stiffness": drive.GetStiffnessAttr().Get(),
                        "damping": drive.GetDampingAttr().Get(),
                        "max_force": drive.GetMaxForceAttr().Get(),
                    }
                    drives.append({"path": path, "before": before, "after": after})
        summary["drive_authored_readback"] = drives
        controller = rt.robot.get_articulation_controller()
        kps, kds = controller.get_gains()
        kps = np.array(kps, copy=True)
        kds = np.array(kds, copy=True)
        finger_indices = [rt.robot.dof_names.index("panda_finger_joint" + str(i)) for i in (1, 2)]
        kps[finger_indices] = args.stiffness
        kds[finger_indices] = 100.0
        controller.set_gains(kps=kps, kds=kds)
        actual_kps, actual_kds = controller.get_gains()
        summary["live_articulation_gain_readback"] = {
            "stiffness": np.asarray(actual_kps)[finger_indices].tolist(),
            "damping": np.asarray(actual_kds)[finger_indices].tolist(),
        }
        if not np.allclose(
            np.asarray(actual_kps)[finger_indices], args.stiffness
        ) or not np.allclose(np.asarray(actual_kds)[finger_indices], 100.0):
            raise RuntimeError("Live articulation gains do not match the requested contact setting")
        summary["drive_readback_scope"] = (
            "USD attributes plus native articulation-controller gain setter and physics-view gain readback"
        )
        if len(drives) != 2 or any(
            x["after"] != {"stiffness": args.stiffness, "damping": 100.0, "max_force": 40.0}
            for x in drives
        ):
            raise RuntimeError("Expected two authored finger drives with requested values")
        for _ in range(12):
            if time.monotonic() >= deadline:
                raise TimeoutError("Deadline exceeded applying drive settings")
            rt.world.step(render=False)
        summary["adaptations"] = rt.adaptations
        home = rt.move_world([2.3, 1.42, 0.95], np.array([0.0, 0.0, 1.0, 0.0]))
        summary["home"] = home
        if not home.get("ik") or home.get("error_m", 1) > 0.008:
            raise RuntimeError("Home unreachable")
        rt.calibrate_wrist()
        bridge = IsaacSceneBridge(rt.world, rt.robot, rt.solver, rt.front, rt.wrist, deadline)
        bridge.cartesian_time_profile = "quintic" if args.smooth else "linear"
        bridge.cartesian_speed_limit_m_s = args.arm_speed
        bridge.cartesian_angular_speed_limit_rad_s = args.angular_speed
        summary["cartesian_time_profile"] = bridge.cartesian_time_profile
        writer = cv2.VideoWriter(
            str(out / "simulation_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480)
        )
        if not writer.isOpened():
            raise RuntimeError("Cannot open engineering video")
        bridge.video_writer = writer
        if args.exact_relation:
            monitor = PlateBaseContactMonitor(rt.stage, lambda: bridge.physics_steps + 1)
        evaluator = MobileObjectEvaluator(
            rt,
            bridge,
            "PlateBlue",
            assembly_delivery=True,
            preplated_initial=True,
            exact_collision_relation=args.exact_relation,
            contact_monitor=monitor,
        )
        bridge.evaluation_hook = evaluator.sample
        if not args.exact_relation:
            evaluator.sample()
        bodies = []
        for name in ("PlateBlue", "Banana"):
            body = SingleRigidPrim("/World/Props/" + name, name="contact_probe_" + name)
            body.initialize()
            bodies.append((name, body))
        baseline = {
            name: np.asarray(body.get_world_pose()[0], dtype=float).copy() for name, body in bodies
        }
        summary["initial_origins"] = {name: p.tolist() for name, p in baseline.items()}
        body_map = dict(bodies)
        geometry = BananaCollisionGeometry(rt.stage, *body_map["Banana"].get_world_pose())
        (out / "exact_collision_spheres_initial.json").write_text(
            json.dumps(geometry.spheres, ensure_ascii=False, indent=2), "utf8"
        )
        original_tick = bridge._tick

        def record_state():
            record = {
                "tick": bridge.physics_steps,
                "joint_positions_m": np.asarray(
                    rt.robot.get_joint_positions()[bridge.fingers]
                ).tolist(),
                "arm_joint_positions_rad": np.asarray(
                    rt.robot.get_joint_positions()[bridge.arm_joints]
                ).tolist(),
                "arm_api_joint_velocities_rad_s": np.asarray(
                    rt.robot.get_joint_velocities()[bridge.arm_joints]
                ).tolist(),
            }
            tcp, rotation = bridge._ee_world()
            record["tcp_world_m"] = np.asarray(tcp).tolist()
            record["tcp_world_quaternion_xyzw"] = rotation.as_quat().tolist()
            basep, baseq = rt.base.get_world_pose()
            record["base_world_m"] = np.asarray(basep).tolist()
            record["base_world_quaternion_wxyz"] = np.asarray(baseq).tolist()
            record["tcp_base_pose_xyzw"] = bridge.get_robot_state().ee_pose.tolist()
            for name, body in bodies:
                p, q = body.get_world_pose()
                record[name] = {
                    "origin": np.asarray(p).tolist(),
                    "quaternion_wxyz": np.asarray(q).tolist(),
                    "lift_m": float(p[2] - baseline[name][2]),
                }
            projection = geometry.evaluate(
                (record["Banana"]["origin"], record["Banana"]["quaternion_wxyz"]),
                (record["PlateBlue"]["origin"], record["PlateBlue"]["quaternion_wxyz"]),
            )
            record["exact_collision_projection"] = {
                k: v for k, v in projection.items() if k != "colliders"
            }
            samples.append(record)

        def tick(*args, **kwargs):
            original_tick(*args, **kwargs)
            record_state()

        bridge._tick = tick

        def grip(close):
            try:
                fb = bridge.execute_gripper(bridge.completed_id + 1, close)
                summary["steps"].append(
                    {
                        "kind": "close" if close else "open",
                        "status": fb.status,
                        "detail": fb.detail,
                        "width_m": fb.state.gripper_width,
                    }
                )
                if fb.status != "completed":
                    raise RuntimeError("Gripper not acknowledged: " + fb.detail)
            finally:
                (out / ("close_qtrace.json" if close else "open_qtrace.json")).write_text(
                    json.dumps(
                        getattr(bridge, "last_gripper_samples", []), ensure_ascii=False, indent=2
                    ),
                    "utf8",
                )

        def pose(target):
            bridge.cartesian_speed_limit_m_s = (
                args.approach_speed
                if args.approach_speed is not None
                and not any(x["kind"] == "pose" for x in summary["steps"])
                else args.arm_speed
            )
            pose_started = time.monotonic()
            pose_tick = bridge.physics_steps
            bp, br = bridge._base_pose()
            pose7 = bridge.get_robot_state().ee_pose.copy()
            pose7[:3] = br.inv().apply(np.asarray(target, dtype=float) - bp)
            fb = bridge.execute_pose(bridge.completed_id + 1, pose7)
            summary["steps"].append(
                {
                    "kind": "pose",
                    "target_world": target,
                    "status": fb.status,
                    "detail": fb.detail,
                    "start_tick": pose_tick,
                    "end_tick": bridge.physics_steps,
                    "simulation_s": (bridge.physics_steps - pose_tick) * rt.world.get_physics_dt(),
                    "wall_clock_s": time.monotonic() - pose_started,
                    "set_speed_m_s": bridge.cartesian_speed_limit_m_s,
                }
            )
            if fb.status != "completed":
                raise RuntimeError("Pose not completed: " + fb.detail)

        if args.exact_relation:
            for _ in range(6):
                bridge._tick()
            if not evaluator.initial_relation_valid:
                raise RuntimeError("Prepared load is not verified before robot commands")
        grip(False)
        pose([2.15, args.rim_y, args.approach_z])
        summary["contact_recording_start_tick"] = bridge.physics_steps + 1
        summary["contact_report_paths"] = rt.contact_report_paths
        contacts = ContactRecorder(
            rt.stage, lambda: bridge.physics_steps + 1, max_records=20000, max_points=100000
        )
        pose([2.15, args.rim_y, args.grasp_z])
        grip(True)
        pose([2.15, args.rim_y, 0.86])
        for _ in range(126):
            bridge._tick()
        if args.short_base_check:
            from .navigation import PlanarNavigator

            bp, _ = rt.base.get_world_pose()
            pose([float(bp[0]), float(bp[1]) + 0.3, 0.98])

            def frame():
                pixels = rt.front.get_rgba()
                if pixels is not None and len(pixels):
                    writer.write(np.asarray(pixels, dtype=np.uint8)[:, :, :3][:, :, ::-1].copy())

            nav = PlanarNavigator(
                rt,
                deadline=deadline,
                frame_sink=frame,
                time_profile="quintic",
                target_acceleration_limit=0.15,
            )

            def nav_tick():
                bridge.physics_steps += 1
                if bridge.physics_steps % 6 == 0:
                    evaluator.sample()
                record_state()

            nav.physics_hook = nav_tick
            try:
                summary["short_base_map"] = nav.build_map(["PlateBlue", "Banana"])
                summary["short_base_move"] = nav.move_to(
                    [float(bp[0]), float(bp[1]) - 0.20], speed=0.25, check_map=True
                )
            finally:
                (out / "short_base_trajectory.json").write_text(
                    json.dumps(nav.trajectory, ensure_ascii=False, indent=2), "utf8"
                )
                nav.stop()
            for _ in range(126):
                bridge._tick()
        summary.update(
            status="probe_completed",
            success=True,
            success_scope="contact probe sequence with optional 0.20 m base move",
        )
    except Exception as exc:
        summary.update(
            status="timeout" if isinstance(exc, TimeoutError) else "error",
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        print(summary["traceback"], flush=True)
    finally:
        summary["elapsed_s"] = time.monotonic() - start
        if monitor is not None:
            (out / "plate_base_contact_monitor.json").write_text(
                json.dumps(monitor.snapshot(), ensure_ascii=False, indent=2), "utf8"
            )
            monitor.close()
        if contacts is not None:
            contact_data = contacts.snapshot()
            contacts.close()
            (out / "contacts.json").write_text(
                json.dumps(contact_data, ensure_ascii=False, indent=2), "utf8"
            )
            summary["contact_report_quality"] = {
                k: v for k, v in contact_data.items() if k != "records"
            }
        if samples:
            summary["max_lift_m"] = {
                name: max(x[name]["lift_m"] for x in samples) for name in ("PlateBlue", "Banana")
            }
            (out / "physics_every_tick.json").write_text(
                json.dumps(samples, ensure_ascii=False, indent=2), "utf8"
            )
        if evaluator is not None:
            summary["physics_evaluation"] = evaluator.result()
            (out / "support_samples.json").write_text(
                json.dumps(evaluator.samples, ensure_ascii=False, indent=2), "utf8"
            )
        if bridge is not None:
            try:
                bridge.stop()
            except Exception as exc:
                summary["stop_error"] = str(exc)
        if writer is not None:
            writer.release()
        (out / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf8")
        print("PLATE_CONTACT_ENGINEERING", str(out), summary.get("status"), flush=True)
        if app is not None:
            app.close()

    return summary

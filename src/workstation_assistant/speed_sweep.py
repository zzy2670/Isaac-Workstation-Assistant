"""Sweep the native planar controller in a fresh Isaac Sim process per trial.

The cup metric uses its local Z axis at every simulation tick during travel.
The 10 degree threshold flags spill risk without modelling fluid dynamics.
"""

import argparse
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from .metrics import stable, tilt_deg

SCENES = Path(__file__).resolve().parents[2] / "scenes"


def measure_motion(rows, *, cup=True):
    """Measure an uninterrupted 60 Hz trace, including egress and docking."""
    if len(rows) < 3 or any(b["tick"] != a["tick"] + 1 for a, b in zip(rows, rows[1:])):
        raise ValueError("Expected at least three consecutive physics ticks")
    xy = np.asarray([row["base_xy"] for row in rows], dtype=float)
    if xy.shape != (len(rows), 2) or not np.isfinite(xy).all():
        raise ValueError("Expected finite XY positions")
    v = np.diff(xy, axis=0) * 60
    speed = np.linalg.norm(v, axis=1)
    metrics = dict(
        peak_speed_m_s=float(speed.max()),
        average_speed_m_s=float(speed.mean()),
        raw_peak_acceleration_m_s2=float(
            np.linalg.norm(np.diff(v, axis=0) * 60, axis=1).max()
        ),
        path_m=float(speed.sum() / 60),
        sample_dt_s=1 / 60,
    )
    if cup:
        tilts = [tilt_deg(row["object"]["quaternion_wxyz"]) for row in rows]
        metrics.update(
            peak_tilt_deg=max(tilts),
            peak_tilt_tick=rows[int(np.argmax(tilts))]["tick"],
            spill_risk=max(tilts) > 10,
            tilt_limit_deg=10,
        )
    return metrics


def navigation_tick(bridge, evaluator, mode, record):
    """Check grasp continuity at 60 Hz and plate support at 10 Hz."""
    bridge.physics_steps += 1
    row = (
        evaluator.sample()
        if evaluator is not None and bridge.physics_steps % 6 == 0
        else None
    )
    # Between evaluation samples, record() refreshes the held body's state.
    record()
    if mode == "empty":
        return
    if not evaluator.object.holding:
        raise RuntimeError("Payload holding lost during navigation")
    if row is not None:
        if mode == "plate" and not row["banana_inside_supported"]:
            raise RuntimeError("Banana no longer supported inside plate")
        if mode == "cup" and not row["upright_within_10_degrees"]:
            raise RuntimeError("Cup tilt exceeded the 10-degree limit")


def run_trial(a):
    """Run a prepared-grasp probe. Each invocation owns one simulator instance."""
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + 300
    summary = dict(
        mode=a.mode,
        layout=a.layout,
        requested_speed_m_s=a.speed,
        requested_acceleration_m_s2=a.acceleration,
        profile=a.profile,
        success=False,
        status="initializing",
        reverse=a.reverse,
    )
    app = rt = bridge = nav = writer = monitor = evaluator = None
    states = []
    navigation_start = None
    navigation_end = None
    try:
        from isaacsim import SimulationApp

        app = SimulationApp(
            {
                "headless": True,
                "renderer": "RayTracedLighting",
                "width": 960,
                "height": 540,
            }
        )
        import cv2
        from .scene_runtime import SceneRuntime
        from .timestamped_camera import TimestampedCamera
        from .bridge import IsaacSceneBridge
        from .evaluation import MobileObjectEvaluator
        from .contact_diagnostics import PlateBaseContactMonitor
        from .navigation import HumanPaceNavigator
        from .banana_plate_geometry import BananaCollisionGeometry

        loaded = a.mode != "empty"
        dock = (2.3, 1.12) if loaded or a.reverse else (-1.8, 1.0)
        scene = (
            "L01_with_cameras.usda" if a.layout == "L01" else "scene_with_cameras.usda"
        )
        rt = SceneRuntime(
            app,
            SCENES / scene,
            dock=dock,
            plated_initial=a.mode == "plate",
            contact_reports=a.mode == "plate",
            filter_fixed_mount_overlap=True,
            preplated_centered=True,
            preplated_x_offset_m=-0.080,
        )
        rt.deadline = deadline
        bp, _ = rt.base.get_world_pose()
        home = rt.move_world(
            [float(bp[0]), float(bp[1]) + 0.3, 0.95], np.array([0.0, 0.0, 1.0, 0.0])
        )
        summary["home"] = home
        if not home.get("ik") or home.get("error_m", 1) > 0.008:
            raise RuntimeError("Initial folded arm unreachable")
        rt.calibrate_wrist()
        overview = TimestampedCamera(
            prim_path="/World/Cameras/Overview",
            name="base_speed_overview",
            resolution=(960, 540),
            frame_clock=rt.frame_clock,
        )
        overview.initialize()
        for _ in range(6):
            rt.world.step(render=True)
        writer = cv2.VideoWriter(
            str(out / "simulation_raw.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10,
            (960, 540),
        )
        if not writer.isOpened():
            raise RuntimeError("Engineering video writer failed")

        def frame():
            rgba = overview.get_rgba()
            if rgba is not None and len(rgba):
                writer.write(
                    np.asarray(rgba, dtype=np.uint8)[:, :, :3][:, :, ::-1].copy()
                )

        bridge = IsaacSceneBridge(
            rt.world, rt.robot, rt.solver, rt.front, rt.wrist, deadline
        )
        bridge.cartesian_time_profile = "quintic"
        bridge.cartesian_speed_limit_m_s = 0.04 if a.mode == "plate" else 0.32
        bridge.cartesian_angular_speed_limit_rad_s = 0.1
        summary["preparation_arm_speed_m_s"] = bridge.cartesian_speed_limit_m_s

        class OverviewWriter:
            def write(self, _):
                frame()

        bridge.video_writer = OverviewWriter()
        if a.mode == "plate":
            monitor = PlateBaseContactMonitor(
                rt.stage, lambda: bridge.physics_steps + 1
            )
        if loaded:
            evaluator = MobileObjectEvaluator(
                rt,
                bridge,
                "PlateBlue" if a.mode == "plate" else "MugBlue",
                assembly_delivery=a.mode == "plate",
                preplated_initial=a.mode == "plate",
                exact_collision_relation=a.mode == "plate",
                contact_monitor=monitor,
            )
            for _ in range(6):
                bridge._tick()
            bridge.evaluation_hook = evaluator.sample
            evaluator.sample()
            if a.mode == "plate" and not evaluator.initial_relation_valid:
                raise RuntimeError("Prepared plate geometry/contact not verified")
            geometry = (
                BananaCollisionGeometry(
                    rt.stage, *evaluator.banana.prim.get_world_pose()
                )
                if a.mode == "plate"
                else None
            )

        def record():
            row = {
                "tick": bridge.physics_steps,
                "base_xy": rt.base.get_world_pose()[0][:2].tolist(),
            }
            if loaded:
                rs = bridge.get_robot_state()
                tcp_live, _ = bridge._ee_world()
                row["tcp_world_m"] = np.asarray(tcp_live).tolist()
                row["gripper_width_m"] = float(rs.gripper_width)
                # Check the 8 cm discontinuity limit between adjacent 60 Hz poses.
                if bridge.physics_steps % 6:
                    observed = bridge.completed_id > 0
                    evaluator.object.read(
                        bridge.physics_steps,
                        np.asarray(tcp_live),
                        rs.gripper_width,
                        observed,
                    )
                    if evaluator.banana:
                        evaluator.banana.read(
                            bridge.physics_steps,
                            np.asarray(tcp_live),
                            rs.gripper_width,
                            False,
                        )
                for key, body in [
                    ("object", evaluator.object),
                    ("banana", evaluator.banana),
                ]:
                    if body:
                        pos, q = body.prim.get_world_pose()
                        row[key] = {
                            "origin": pos.tolist(),
                            "quaternion_wxyz": q.tolist(),
                        }
                if geometry:
                    projection = geometry.evaluate(
                        (row["banana"]["origin"], row["banana"]["quaternion_wxyz"]),
                        (row["object"]["origin"], row["object"]["quaternion_wxyz"]),
                    )
                    row["radius_m"] = projection["max_radial_m"]
            states.append(row)

        original_tick = bridge._tick

        def tick(*args, **kwargs):
            original_tick(*args, **kwargs)
            record()

        bridge._tick = tick

        def pose(xyz):
            bp, br = bridge._base_pose()
            pose7 = bridge.get_robot_state().ee_pose.copy()
            pose7[:3] = br.inv().apply(np.asarray(xyz) - bp)
            f = bridge.execute_pose(bridge.completed_id + 1, pose7)
            summary.setdefault("grip_steps", []).append(
                {"kind": "pose", "target": xyz, "status": f.status, "detail": f.detail}
            )
            if f.status != "completed":
                raise RuntimeError("Prepared grasp motion failed: " + f.detail)

        def grip(close):
            f = bridge.execute_gripper(bridge.completed_id + 1, close)
            summary.setdefault("grip_steps", []).append(
                {
                    "kind": "close" if close else "open",
                    "status": f.status,
                    "detail": f.detail,
                    "width_m": f.state.gripper_width,
                }
            )
            if f.status != "completed":
                raise RuntimeError("Prepared gripper did not settle: " + f.detail)

        if loaded:
            grip(False)
            if a.mode == "plate":
                pose([2.15, 1.482, 0.86])
                pose([2.15, 1.482, 0.778])
                grip(True)
                pose([2.15, 1.482, 0.86])
            else:
                cp = evaluator.object.prim.get_world_pose()[0]
                x, y = float(cp[0]), float(cp[1])
                summary["truth_grasp_position"] = [x, y, a.cup_grasp_z]
                pose([x, y, 0.93])
                pose([x, y, a.cup_grasp_z])
                grip(True)
                pose([x, y, 0.94])
            for _ in range(126):
                bridge._tick()
            if not evaluator.object.verified_lift:
                raise RuntimeError(
                    "Payload not physically held/lifted; base speed was not tested"
                )
            pose([float(bp[0]), float(bp[1]) + 0.3, 0.98])
            for _ in range(18):
                bridge._tick()
            summary["pre_navigation_physics"] = evaluator.result()
            if a.mode == "plate" and not (
                summary["pre_navigation_physics"][
                    "banana_inside_during_plate_transport"
                ]
                is True
                and summary["pre_navigation_physics"]["relation_observations_valid"]
                is True
            ):
                raise RuntimeError(
                    "Prepared load relation failed before base navigation; speed not tested"
                )
        nav = HumanPaceNavigator(
            rt,
            deadline=deadline,
            frame_sink=frame,
            time_profile="quintic",
            target_acceleration_limit=a.acceleration,
        )

        def hook():
            navigation_tick(bridge, evaluator, a.mode, record)

        nav.physics_hook = hook
        summary["map"] = nav.build_map(
            ["PlateBlue", "Banana"]
            if a.mode == "plate"
            else (["MugBlue"] if a.mode == "cup" else [])
        )
        # build_map advances the controller, so its last pose anchors the differences.
        navigation_start = len(states) - 1
        start_tick = nav.ticks
        summary["navigation_metric_start_tick"] = start_tick
        nav_start = time.monotonic()
        summary["navigation_initial_xy"] = nav.xy().tolist()
        if loaded or a.reverse:
            summary["egress"] = nav.move_to([2.3, 0.80], speed=0.4, check_map=True)
            goal = None
            for candidate in [[-1.8, 1.0], [-1.8, 0.9], [-1.8, 0.8]]:
                if nav.point_free(candidate):
                    rr = nav.plan(candidate)
                    if rr is not None:
                        goal = candidate
                        route = rr
                        break
            if goal is None:
                raise RuntimeError("No verified free destination dock")
        else:
            goal = [2.3, 0.8]
            route = nav.plan(goal)
            if route is None:
                raise RuntimeError("No source route")
        summary["route"] = route
        summary["selected_goal"] = goal
        if a.profile == "continuous":
            summary["route_execution"] = nav.follow_continuous(
                route, speed=a.speed, acceleration=a.acceleration
            )
        else:
            summary["route_execution"] = nav.follow(route, speed=a.speed)
        if not loaded and not a.reverse:
            summary["final_docking"] = nav.move_to(
                [2.3, 1.12], speed=0.25, check_map=True
            )
        summary["navigation_wall_s"] = time.monotonic() - nav_start
        summary["navigation_sim_s"] = (nav.ticks - start_tick) / 60
        summary["navigation_final_xy"] = nav.xy().tolist()
        summary["navigation_completed"] = True
        navigation_end = len(states)
        settle_started = bridge.physics_steps
        bodies = ("object", "banana") if a.mode == "plate" else ("object",)
        for _ in range(360 if loaded else 126):
            bridge._tick()
            if (
                loaded
                and bridge.physics_steps % 6 == 0
                and bridge.physics_steps - settle_started >= 120
            ):
                if stable(evaluator.samples, lambda row: True, required_bodies=bodies):
                    break
        summary["final_stability_wait_sim_s"] = (
            bridge.physics_steps - settle_started
        ) / 60
        summary["route_dock_and_stability_sim_s"] = (
            summary["navigation_sim_s"] + summary["final_stability_wait_sim_s"]
        )
        payload_ok = True
        if loaded:
            ev = evaluator.result()
            summary["physics_evaluation"] = ev
            rows = evaluator.samples
            end = rows[-1]["tick"]
            tail = [x for x in rows if x["tick"] >= end - 120]
            settled = stable(rows, lambda row: True, required_bodies=bodies)
            metrics = {}
            for name in ["object"] + (["banana"] if a.mode == "plate" else []):
                xyz = np.asarray([x[name]["origin"] for x in tail])
                qs = np.asarray([x[name]["quaternion_wxyz"] for x in tail])
                qs /= np.linalg.norm(qs, axis=1)[:, None]
                metrics[name] = {
                    "position_change_m": float(
                        np.linalg.norm(xyz - xyz[-1], axis=1).max()
                    ),
                    "orientation_change_rad": float(
                        (2 * np.arccos(np.clip(np.abs(qs @ qs[-1]), 0, 1))).max()
                    ),
                }
            summary["final_2s_stability"] = metrics
            summary["final_2s_stable"] = settled
            summary["final_stability_window_ticks"] = (
                [tail[0]["tick"], tail[-1]["tick"]] if tail else None
            )
            payload_ok = (
                ev["verified_held_lift"]
                and evaluator.object.holding
                and settled
                and not evaluator.object.discontinuous
            )
            if a.mode == "plate":
                payload_ok = (
                    payload_ok
                    and ev["banana_inside_during_plate_transport"] is True
                    and ev["relation_observations_valid"] is True
                )
            if a.mode == "plate":
                held = [
                    x
                    for x in states
                    if x.get("object", {}).get("origin", [0, 0, 0])[2]
                    - evaluator.object.initial[2]
                    > 0.04
                ]
                summary["held_every_tick_max_radius_m"] = max(
                    (x["radius_m"] for x in held), default=None
                )
                mon = monitor.snapshot()
                ticks = [x["step"] for x in mon.get("steps", [])]
                complete = (
                    not mon.get("overflow", True)
                    and not mon.get("errors")
                    and len(ticks) == bridge.physics_steps
                    and ticks == list(range(1, bridge.physics_steps + 1))
                )
                summary["dedicated_contact_complete"] = complete
                payload_ok = (
                    payload_ok
                    and bool(held)
                    and summary["held_every_tick_max_radius_m"] <= 0.106
                    and complete
                )
        summary.update(
            success=bool(payload_ok),
            status="passed" if payload_ok else "failed_payload_validation",
        )
    except Exception as exc:
        summary.update(
            status="timeout" if isinstance(exc, TimeoutError) else "failed",
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        print(summary["traceback"], flush=True)
    finally:
        if nav:
            summary["navigation_trajectory"] = nav.trajectory
            try:
                nav.stop()
            except Exception as ex:
                summary["nav_stop_error"] = repr(ex)
        if navigation_start is not None:
            travel = states[navigation_start:navigation_end]
            if len(travel) >= 3:
                summary["navigation_ticks"] = [travel[0]["tick"], travel[-1]["tick"]]
                try:
                    measured = measure_motion(travel, cup=a.mode == "cup")
                except ValueError as error:
                    summary.update(
                        success=False, status="invalid_motion", error=str(error)
                    )
                else:
                    summary["measured_base"] = measured
                    if measured.get("spill_risk") and summary["success"]:
                        summary.update(success=False, status="tilt_limit_exceeded")
        if monitor:
            mon = monitor.snapshot()
            (out / "plate_base_contact_monitor.json").write_text(
                json.dumps(mon, ensure_ascii=False), "utf8"
            )
            summary["contact_monitor_quality"] = {
                k: v for k, v in mon.items() if k != "steps"
            }
            monitor.close()
        if evaluator:
            (out / "physics_samples.json").write_text(
                json.dumps(evaluator.samples, ensure_ascii=False), "utf8"
            )
        if states:
            (out / "state_every_tick.json").write_text(
                json.dumps(states, ensure_ascii=False), "utf8"
            )
        if writer:
            writer.release()
        summary["wall_s_including_init"] = time.monotonic() - started
        (out / "result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), "utf8"
        )
        print("BASE_SPEED_RESULT", str(out), summary["status"], flush=True)
        if app:
            app.close()
    return summary


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["empty", "cup", "plate"], default="cup")
    parser.add_argument("--layout", choices=["L01", "L02"], default="L02")
    parser.add_argument("--speed", type=positive, nargs="+", required=True, help="m/s")
    parser.add_argument(
        "--acceleration", type=positive, nargs="+", required=True, help="m/s²"
    )
    parser.add_argument(
        "--profile", choices=["segmented", "continuous"], default="continuous"
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Return to the workstation even when empty",
    )
    parser.add_argument("--cup-grasp-z", type=positive, default=0.82)
    args = parser.parse_args(argv)
    if len(args.speed) == len(args.acceleration) == 1:
        args.speed = args.speed[0]
        args.acceleration = args.acceleration[0]
        return 0 if run_trial(args)["success"] else 1
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for i, (speed, acceleration) in enumerate(product(args.speed, args.acceleration)):
        out = args.out / f"trial_{i:03d}"
        command = [
            sys.executable,
            "-m",
            "workstation_assistant.speed_sweep",
            "--out",
            str(out),
            "--mode",
            args.mode,
            "--layout",
            args.layout,
            "--speed",
            str(speed),
            "--acceleration",
            str(acceleration),
            "--profile",
            args.profile,
            "--cup-grasp-z",
            str(args.cup_grasp_z),
        ]
        if args.reverse:
            command.append("--reverse")
        proc = subprocess.run(command, check=False)
        path = out / "result.json"
        result = json.loads(path.read_text("utf8")) if path.is_file() else {}
        results.append(
            dict(
                trial=out.name,
                requested_speed_m_s=speed,
                requested_acceleration_m_s2=acceleration,
                success=proc.returncode == 0 and result.get("success", False),
                status=result.get("status", "process_failed"),
                measured_base=result.get("measured_base"),
            )
        )
        (args.out / "sweep.json").write_text(json.dumps(results, indent=2), "utf8")
    return 0 if all(row["success"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

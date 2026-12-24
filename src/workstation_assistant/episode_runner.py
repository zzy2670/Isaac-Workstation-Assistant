"""Dispatch the archived dialogue and run calibrated T1–T5 skills on live state.

Import the simulator only after the offline plan and scene checks have passed.
The offline grid uses the recorded, height-filtered collision envelopes.
The live controller rebuilds those envelopes from the current articulation.
"""

import json
import time
from pathlib import Path
import numpy as np

from .dialogue import Dialogue
from .grid import Grid

ROOT = Path(__file__).resolve().parents[2]
SCENES = {
    "L01": "L01_with_cameras.usda",
    "L02": "scene_with_cameras.usda",
    "L03": "L03_with_cameras.usda",
}
LAYOUTS = {"T1": ("L02",), "T2": ("L02",), "T3": ("L02",), "T4": ("L01", "L02"), "T5": ("L03",)}
ROBOT = Path("official_assets/Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd")
PLATE_SEQUENCE = ["assemble_banana", "lift_plate", "carry_to_workstation", "place_plate"]


def resolve_scene(task, scene):
    """Resolve a layout code or a camera-equipped USDA entry point."""
    path = ROOT / "scenes" / SCENES[scene] if scene in SCENES else Path(scene).resolve()
    layout = next((k for k, name in SCENES.items() if name == path.name), None)
    if layout not in LAYOUTS.get(task, ()):
        raise ValueError(f"{task} requires a camera scene for {LAYOUTS.get(task,())}")
    if not path.is_file():
        raise FileNotFoundError(path)
    content = path.read_text("utf8")
    if not content.startswith("#usda") or 'def Camera "Overview"' not in content:
        raise ValueError(f"Missing USDA header or Overview camera in {path}")
    return layout, path


def pending_order(task, layout):
    """Replay the recorded turns, checking the memory probe and correction."""
    key = "T3" if task == "T3" else f"{task} {layout}"
    trials = json.loads((ROOT / "benchmarks/trials.json").read_text("utf8"))
    turns = next(row["turns"] for row in trials if row["id"] == key)
    dialogue = (
        Dialogue(("target_kind", "container_color", "destination")) if task == "T3" else Dialogue()
    )
    if task == "T3":
        if turns[0]["decision"]["skills"] != PLATE_SEQUENCE:
            raise ValueError("Expected banana assembly before plate transport")
        dialogue.record(
            turns[0]["input"],
            dict(
                status="ready",
                intent="assemble_and_deliver",
                target_kind="banana",
                target_color="",
                container_color="blue",
                destination="D",
                revision=0,
                assistant_message="",
                should_execute=True,
            ),
        )
    else:
        for turn in turns:
            d = turn["decision"]
            if "status" in d:
                dialogue.record(turn["input"], d)
        if task == "T1" and (
            turns[-1]["decision"]["remembered_color"] != dialogue.recall()
            or turns[-1]["decision"]["should_execute"]
        ):
            raise ValueError("Ownership memory probe failed")
        if task in ("T1", "T2") and (
            turns[0]["decision"]["status"] != "needs_clarification"
            or turns[0]["decision"]["should_execute"]
        ):
            raise ValueError("Ambiguous instruction authorized motion")
        if task == "T2" and [
            (d["decision"]["target_color"], d["decision"]["revision"]) for d in turns[1:]
        ] != [("yellow", 0), ("pink", 1)]:
            raise ValueError("Expected yellow-to-pink revision")
    return dialogue


def target_for(task, decision):
    """Map validated language slots to the calibrated physical skill."""
    kind = decision["target_kind"]
    if decision["destination"] == "D":
        if task == "T3" and kind == "banana" and decision["container_color"] == "blue":
            return "PlateBlue"
        if task == "T2" and kind == "highlighter" and decision["target_color"] == "pink":
            return "PenPink"
        if (
            task in ("T1", "T4", "T5")
            and kind in ("cup", "mug")
            and decision["target_color"] == "blue"
        ):
            return "MugBlue"
    raise ValueError("Decision does not match the selected task")


def check_routes(task, layout):
    """Check both directions against a frozen planning map, without Isaac Sim."""
    maps = json.loads((ROOT / "benchmarks/maps.json").read_text("utf8"))
    data = maps[("T5 " if task == "T5" else "T4 ") + layout]

    def rectangles(offset):
        for name, boxes in data["bounds"].items():
            for lo, hi in boxes:
                dx = offset if name == "ObstacleBlocker" else 0
                yield ([lo[0] + dx, lo[1]], [hi[0] + dx, hi[1]])

    if task == "T5" and Grid(data["start"], rectangles(0)).plan(data["goal"]) is not None:
        raise RuntimeError("Expected initial whiteboard blockage")
    bounds = list(rectangles(data.get("offset_m", 0)))
    legs = {"return": (data["goal"], delivery_dock(task))}
    if task != "T3":
        legs["outbound"] = (data["start"], data["goal"])
    result = {}
    for name, (start, goal) in legs.items():
        route = Grid(start, bounds).plan(goal)
        if route is None:
            raise RuntimeError(f"No {name} path in {layout}")
        result[name] = route
    if task == "T5":
        result["whiteboard_shift_m"] = data["offset_m"]
    return result


def delivery_dock(task):
    """Return the calibrated Panda base position in metres at the delivery desk."""
    if task == "T3":
        return [-1.8, 1.0]
    return [-1.65, 1.0 if task == "T2" else 0.85]


def run_episode(task, scene, *, dry_run=False, output=None):
    layout, path = resolve_scene(task, scene)
    order = pending_order(task, layout)
    revision = order.recall("revision")
    plan = {
        "task": task,
        "layout": layout,
        "scene": path.name,
        "revision": revision,
        "dry_run": dry_run,
    }

    def execute(decision):
        target = target_for(task, decision)
        plan.update(target=target, decision=decision)
        if task == "T3":
            plan["skills"] = PLATE_SEQUENCE.copy()
        if dry_run:
            plan["routes"] = check_routes(task, layout)
            return {}
        if not (path.parent / ROBOT).is_file():
            raise FileNotFoundError(f"Mount {path.parent/ROBOT} as described in scenes/README.md")
        out = Path(output or ROOT / "runs" / f"{task}_{layout}_{time.time_ns()}").resolve()
        plan["output"] = str(out)
        result = _simulate(path, out, plan)
        plan["status"] = result["status"]
        if result.get("error"):
            plan["error"] = result["error"]
        return {"physical_success": result["success"]}

    passed = order.dispatch(revision, execute)
    if not dry_run:
        plan["success"] = passed
    return plan


class _Audit:
    def __init__(self, out):
        self.run_dir = out

    def write(self, path, obj):
        dest = self.run_dir / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_number), "utf8")
        return dest

    def image(self, path, pixels):
        from PIL import Image

        dest = self.run_dir / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(dest)
        return dest


def _number(item):
    if isinstance(item, (np.generic, np.ndarray)):
        return item.tolist()
    raise TypeError(type(item).__name__)


def _simulate(scene, out, plan):
    from isaacsim import SimulationApp

    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    app = SimulationApp(
        {"headless": True, "renderer": "RayTracedLighting", "width": 1280, "height": 540}
    )
    try:
        return _control(app, scene, out, plan, started)
    finally:
        app.close()


def _control(app, scene, out, plan, started):
    """Share a physical clock across camera capture, manipulation, and driving."""
    task = plan["task"]
    expected = plan["target"]
    handle = expected == "MugBlue"
    plated = task == "T3"
    deadline = started + 300
    summary = {
        **plan,
        "success": False,
        "status": "initializing",
        "phase_events": [],
        "phase_snapshots": {},
    }
    audit = _Audit(out)
    rt = bridge = writer = monitor = evaluator = nav = yellow = None
    states = []
    navigations = []
    video_frame_ticks = []
    active_phase = "initializing"
    try:
        import cv2
        from scipy.spatial.transform import Rotation
        from pxr import UsdGeom
        from .scene_runtime import SceneRuntime, optical_orientation
        from .timestamped_camera import TimestampedCamera
        from .bridge import IsaacSceneBridge
        from .evaluation import MobileObjectEvaluator
        from .contact_diagnostics import PlateBaseContactMonitor
        from .manipulation_contacts import HandleContactRecorder, banana_placement_target
        from .navigation import HumanPaceNavigator
        from .dynamic_obstacles import refresh_navigation, handle_dynamic_blockage
        from .metrics import tilt_deg

        dock = (2.45, 1.12) if plated else (-1.8, 1.0)
        rt = SceneRuntime(
            app,
            scene,
            dock=dock,
            filter_fixed_mount_overlap=True,
            contact_reports=handle or plated,
            cup_handle_edge_fixture=handle,
        )
        rt.deadline = deadline
        home = rt.move_world([dock[0], dock[1] + 0.3, 0.98], np.array([0.0, 0.0, 1.0, 0.0]))
        summary["home"] = home
        if not home.get("ik"):
            raise RuntimeError("Folded initial arm unreachable")
        rt.calibrate_wrist()
        overview = TimestampedCamera(
            prim_path="/World/Cameras/Overview",
            name="room_overview",
            resolution=(640, 540),
            frame_clock=rt.frame_clock,
        )
        overview.initialize()
        for _ in range(6):
            rt.world.step(render=True)
        writer = cv2.VideoWriter(
            str(out / "simulation_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 540)
        )
        if not writer.isOpened():
            raise RuntimeError("Cannot record native frames")
        bridge = IsaacSceneBridge(rt.world, rt.robot, rt.solver, rt.front, rt.wrist, deadline)
        bridge.cartesian_time_profile = "quintic"
        bridge.cartesian_speed_limit_m_s = 0.12
        bridge.cartesian_angular_speed_limit_rad_s = 0.8 if handle else 0.1

        def frame(_=None):
            left = overview.get_rgba()
            right = rt.front.get_rgba()
            if left is None or right is None or not len(left) or not len(right):
                return
            l = cv2.resize(np.asarray(left, dtype=np.uint8)[:, :, :3][:, :, ::-1], (640, 540))
            r = cv2.resize(np.asarray(right, dtype=np.uint8)[:, :, :3][:, :, ::-1], (640, 540))
            f = np.hstack([l, r])
            cv2.putText(f, active_phase, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
            writer.write(f)
            video_frame_ticks.append(
                {
                    "frame_index": len(video_frame_ticks),
                    "tick": bridge.physics_steps,
                    "phase": active_phase,
                }
            )

        class Writer:
            def write(self, _):
                frame()

        bridge.video_writer = Writer()
        if handle:
            monitor = HandleContactRecorder(rt.stage, lambda: bridge.physics_steps + 1)
        if plated:
            monitor = PlateBaseContactMonitor(rt.stage, lambda: bridge.physics_steps + 1)
        evaluator = MobileObjectEvaluator(
            rt,
            bridge,
            expected,
            assembly_delivery=plated,
            exact_collision_relation=plated,
            contact_monitor=monitor if plated else None,
        )
        if task == "T2":
            from isaacsim.core.prims import SingleRigidPrim

            yellow = SingleRigidPrim("/World/Props/PenYellow", name="untargeted_yellow_evidence")
            yellow.initialize()
            yp, yq = yellow.get_world_pose()
            summary["untargeted_yellow_initial"] = {
                "origin": yp.tolist(),
                "quaternion_wxyz": yq.tolist(),
            }
        for _ in range(6):
            bridge._tick()
        bridge.evaluation_hook = evaluator.sample
        evaluator.sample()
        original_tick = bridge._tick

        def record():
            tcp, _ = bridge._ee_world()
            rs = bridge.get_robot_state()
            if bridge.physics_steps % 6:
                evaluator.object.read(
                    bridge.physics_steps, np.asarray(tcp), rs.gripper_width, bridge.completed_id > 0
                )
            op, oq = evaluator.object.prim.get_world_pose()
            tilt = tilt_deg(oq)
            states.append(
                {
                    "tick": bridge.physics_steps,
                    "phase": active_phase,
                    "base_xy": rt.base.get_world_pose()[0][:2].tolist(),
                    "tcp": np.asarray(tcp).tolist(),
                    "width": float(rs.gripper_width),
                    "object": {"origin": op.tolist(), "quaternion_wxyz": oq.tolist()},
                    "tilt_degrees": tilt,
                }
            )
            if plated:
                if bridge.physics_steps % 6:
                    evaluator.banana.read(
                        bridge.physics_steps,
                        np.asarray(tcp),
                        rs.gripper_width,
                        bridge.completed_id > 0,
                    )
                bp, bq = evaluator.banana.prim.get_world_pose()
                proj = evaluator.collision_geometry.evaluate((bp, bq), (op, oq))
                states[-1].update(
                    banana={"origin": bp.tolist(), "quaternion_wxyz": bq.tolist()},
                    radius_m=proj["max_radial_m"],
                )
            if yellow:
                yp, yq = yellow.get_world_pose()
                states[-1]["untargeted_yellow"] = {
                    "origin": yp.tolist(),
                    "quaternion_wxyz": yq.tolist(),
                }
            if expected.startswith("Mug") and active_phase == "loaded_room_transport" and tilt > 10:
                raise RuntimeError("Cup exceeded 10 degree upright limit at actual physics tick")
            states[-1]["holding"] = bool(evaluator.object.holding)
            if active_phase == "loaded_room_transport" and not evaluator.object.holding:
                raise RuntimeError("Object holding lost at actual transport physics tick")

        def tick(*ar, **kw):
            original_tick(*ar, **kw)
            record()

        bridge._tick = tick

        def external_nav_observer():
            if bridge.physics_steps % 6 == 0:
                evaluator.sample()
            record()

        bridge.external_nav_tick_observer = external_nav_observer

        def wait(seconds):
            for _ in range(int(seconds * 60)):
                bridge._tick(render=bridge.physics_steps % 6 == 0)

        def phase(name):
            nonlocal active_phase
            active_phase = name
            event = {
                "phase": name,
                "tick": bridge.physics_steps,
                "wall_s": time.monotonic() - started,
            }
            summary["phase_events"].append(event)
            rt.calibrate_wrist()
            active_board = getattr(rt, "moving_whiteboard", None)
            for _ in range(
                0 if name == "outbound_empty" and active_board and not active_board.finished else 6
            ):
                bridge._tick(render=True)
            paths = {}
            for label, cam in [("overview", overview), ("front", rt.front), ("wrist", rt.wrist)]:
                rgba = cam.get_rgba()
                if rgba is None or not len(rgba):
                    raise RuntimeError("Missing camera frame: " + label)
                paths[label] = str(audit.image(f"{name}_{label}.png", np.asarray(rgba)[:, :, :3]))
            summary["phase_snapshots"][name] = paths
            if handle and name == "object_held":
                cup_p, cup_q = evaluator.object.prim.get_world_pose()
                cup_rotation = Rotation.from_quat(np.asarray(cup_q)[[1, 2, 3, 0]])
                target = np.asarray(cup_p) + cup_rotation.apply([0.067, 0, 0.044])
                position = target + cup_rotation.apply([0, 0.32, 0]) + np.array([0, 0, 0.06])
                closeup = TimestampedCamera(
                    prim_path="/World/Cameras/HandleEvidence",
                    name="handle_evidence_camera",
                    resolution=(640, 480),
                    frame_clock=rt.frame_clock,
                )
                closeup.initialize()
                closeup.set_clipping_range(0.01, 10.0)
                closeup.set_world_pose(
                    position, optical_orientation(position, target, [0, 0, 1]), camera_axes="usd"
                )
                closeup.prim.GetAttribute("focalLength").Set(36.0)
                for _ in range(6):
                    bridge._tick(render=True)
                rgba = closeup.get_rgba()
                if rgba is not None and len(rgba):
                    paths["handle_closeup"] = str(
                        audit.image(f"{name}_handle_closeup.png", np.asarray(rgba)[:, :, :3])
                    )
                    summary["handle_evidence_camera"] = {
                        "position_world_m": position.tolist(),
                        "target_world_m": target.tolist(),
                        "tick": bridge.physics_steps,
                    }
            audit.write("progress.json", summary)

        def pose(xyz, world_orientation=None):
            bp, br = bridge._base_pose()
            v = bridge.get_robot_state().ee_pose.copy()
            v[:3] = br.inv().apply(np.asarray(xyz) - bp)
            if world_orientation is not None:
                v[3:] = (br.inv() * world_orientation).as_quat()
            f = bridge.execute_pose(bridge.completed_id + 1, v)
            summary.setdefault("motion_steps", []).append(
                {
                    "phase": active_phase,
                    "kind": "pose",
                    "target": list(xyz),
                    "status": f.status,
                    "detail": f.detail,
                }
            )
            if f.status != "completed":
                raise RuntimeError("Pose failed " + str(xyz) + ": " + f.detail)

        def grip(close):
            f = bridge.execute_gripper(bridge.completed_id + 1, close)
            summary.setdefault("motion_steps", []).append(
                {
                    "phase": active_phase,
                    "kind": "close" if close else "open",
                    "status": f.status,
                    "detail": f.detail,
                    "width_m": float(f.state.gripper_width),
                }
            )
            if f.status != "completed":
                last = bridge.last_gripper_samples[-1] if bridge.last_gripper_samples else {}
                # Contact jitter can permit a lift attempt. The evaluator verifies the lift.
                range_limit = 0.0004 if handle else 0.0002
                speed_limit = 0.005 if plated else 0.012
                refined = (
                    close
                    and last.get("window_sim_s", 0) >= 0.3
                    and last.get("joint_window_range_m", 1) < range_limit
                    and last.get("finger_window_range_m", 1) < range_limit
                    and last.get("joint_max_step_speed_m_s", 1) < speed_limit
                    and last.get("finger_max_step_speed_m_s", 1) < speed_limit
                )
                if not refined:
                    raise RuntimeError("Gripper ACK failed: " + f.detail)
                summary.setdefault("ack_refinements", []).append(
                    {
                        "phase": active_phase,
                        "reason": "small contact servo jitter; this ACK only permits attempting a real lift, and never establishes grasp success",
                        "old_range_limit_m": 0.0002,
                        "new_range_limit_m": range_limit,
                        "window_s": 0.3,
                        "old_step_speed_limit_m_s": 0.002,
                        "new_step_speed_limit_m_s": speed_limit,
                        "actual_last_sample": last,
                    }
                )

        def drive(goal, loaded):
            nonlocal nav
            prepared = getattr(rt, "prepared_outbound_nav", None) if not loaded else None
            nav = prepared or HumanPaceNavigator(
                rt,
                deadline=deadline,
                frame_sink=frame,
                time_profile="quintic",
                target_acceleration_limit=0.3 if loaded else 3.0,
            )
            if prepared:
                rt.prepared_outbound_nav = None

            def hook():
                bridge.physics_steps += 1
                if bridge.physics_steps % 6 == 0:
                    row = evaluator.sample()
                    if loaded and not evaluator.object.holding:
                        raise RuntimeError("Actual object holding lost in navigation")
                    if (
                        loaded
                        and expected.startswith("Mug")
                        and not row["upright_within_10_degrees"]
                    ):
                        raise RuntimeError("Cup exceeded 10 degree upright criterion")
                record()

            nav.physics_hook = hook
            if not prepared:
                nav.build_map([expected] if loaded else [])
            board = getattr(rt, "moving_whiteboard", None)
            if board:
                if nav not in rt.dynamic_navigators:
                    rt.dynamic_navigators.append(nav)
                if board.last_bbox:
                    refresh_navigation(nav, board)
            start = nav.ticks
            route = nav.plan(goal)
            if route is None:
                raise RuntimeError("No safe route to " + str(goal))
            result = nav.follow_continuous(
                route, speed=0.5 if loaded else 2.0, acceleration=0.3 if loaded else 3.0
            )
            navigations.append(
                {
                    "stage": "S_to_D_loaded" if loaded else "D_to_S_empty",
                    "route": route,
                    "goal": goal,
                    "execution": result,
                    "trajectory": nav.trajectory,
                    "sim_s": (nav.ticks - start) / 60,
                }
            )
            nav.stop()
            rt.sync_base()

        def nav_to_D():
            nonlocal nav
            nav = HumanPaceNavigator(
                rt,
                deadline=deadline,
                frame_sink=frame,
                time_profile="quintic",
                target_acceleration_limit=0.3,
            )

            def hook():
                bridge.physics_steps += 1
                if bridge.physics_steps % 6 == 0:
                    row = evaluator.sample()
                    if not row["banana_inside_supported"] or not evaluator.object.holding:
                        raise RuntimeError("Load relation lost during full-room transport")
                record()

            nav.physics_hook = hook
            nav.build_map(["PlateBlue", "Banana"])
            start = nav.ticks
            egress = nav.move_to([2.3, 0.80], speed=0.4, check_map=True)
            goal = None
            for candidate in [[-1.8, 1.0], [-1.8, 0.9], [-1.8, 0.8]]:
                if nav.point_free(candidate):
                    route = nav.plan(candidate)
                    if route is not None:
                        goal = candidate
                        break
            if goal is None:
                raise RuntimeError("No safe workstation route")
            result = nav.follow_continuous(route, speed=0.5, acceleration=0.3)
            navigations.append(
                {
                    "stage": "loaded_S_to_D",
                    "route": route,
                    "goal": goal,
                    "egress": egress,
                    "execution": result,
                    "trajectory": nav.trajectory,
                    "sim_s": (nav.ticks - start) / 60,
                }
            )
            nav.stop()
            rt.sync_base()
            rt.point_front_at_table((-1.35, 1.36))
            rt.calibrate_wrist()

        summary["adaptations"] = rt.adaptations
        if plated:
            phase("initial_separated")
            initial = evaluator.result()
            summary["initial_physics"] = initial
            if initial["last_state"]["banana_inside_supported"]:
                raise RuntimeError("Banana was not initially separated")
            phase("banana_grasp")
            grip(False)
            cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            bounds = cache.ComputeWorldBound(
                rt.stage.GetPrimAtPath("/World/Props/Banana")
            ).ComputeAlignedRange()
            center = (np.asarray(bounds.GetMin()) + np.asarray(bounds.GetMax())) / 2
            pose([float(center[0]), float(center[1]), 0.90])
            pose([float(center[0]), float(center[1]), float(center[2] - 0.006)])
            grip(True)
            bridge.cartesian_speed_limit_m_s = 0.06
            pose([float(center[0]), float(center[1]), 0.93])
            wait(0.6)
            if not evaluator.banana.verified_lift:
                raise RuntimeError("Banana real grasp/lift not verified")
            phase("banana_place")
            pp, _ = evaluator.object.prim.get_world_pose()
            bp, _ = evaluator.banana.prim.get_world_pose()
            tcp, _ = bridge._ee_world()
            target = banana_placement_target(pp, bp, tcp)
            pose([float(target[0]), float(target[1]), 0.93])
            bridge.cartesian_speed_limit_m_s = 0.04
            pose(target.tolist())
            grip(False)
            pose([float(target[0]), float(target[1]), 0.92])
            wait(2.2)
            phase("assembly_verified")
            summary["post_assembly_physics"] = evaluator.result()
            if not evaluator.assembly_verified:
                raise RuntimeError(
                    "Released banana did not satisfy full inside/contact/stability/withdrawal assembly criteria"
                )
            phase("plate_grasp")
            pp, _ = evaluator.object.prim.get_world_pose()
            rim = [float(pp[0]), float(pp[1] - 0.113), 0.778]
            pose([rim[0], rim[1], 0.86])
            pose(rim)
            grip(True)
            pose([rim[0], rim[1], 0.86])
            wait(0.6)
            if not evaluator.object.verified_lift:
                raise RuntimeError("Loaded plate real grasp/lift not verified")
            bp, _ = rt.base.get_world_pose()
            pose([float(bp[0]), float(bp[1]) + 0.3, 0.98])
            wait(0.3)
            phase("loaded_ready")
            summary["pre_transport_physics"] = evaluator.result()
            if evaluator.result()["banana_inside_during_plate_transport"] is not True:
                raise RuntimeError("Loaded relation failed before full route")
            phase("loaded_room_transport")
            nav_to_D()
            phase("workstation_docked")
            phase("plate_release")
            pp, _ = evaluator.object.prim.get_world_pose()
            tcp, _ = bridge._ee_world()
            offset = np.asarray(pp) - np.asarray(tcp)
            desired = np.array([-1.35, 1.36, 0.756])
            target = desired - offset
            summary["plate_delivery_calibration"] = {
                "observed_origin_tcp_offset_m": offset.tolist(),
                "desired_plate_origin_m": desired.tolist(),
                "tcp_target_m": target.tolist(),
            }
            pose([float(target[0]), float(target[1]), 0.90])
            pose(target.tolist())
            grip(False)
            pose([float(target[0]), float(target[1]), 0.90])
            wait(2.3)
        else:
            phase("initial_source_objects")
            summary["initial_physics"] = evaluator.result()
            if task == "T5":
                phase("blocked_human_assistance")
                summary["obstacle_handling"] = handle_dynamic_blockage(
                    rt, bridge, overview, None, audit, deadline, plan["decision"], frame
                )
                if not summary["obstacle_handling"].get("resume_passed"):
                    raise RuntimeError("Blocked/help/physical-recheck/resume failed")
            phase("outbound_empty")
            drive([2.3, 0.80], False)
            if task == "T5":
                from .dynamic_obstacles import probe_whiteboard, verify_relocation

                handling = summary["obstacle_handling"]
                handling["collision_after"] = probe_whiteboard()
                if not rt.moving_whiteboard.finished or not verify_relocation(
                    handling["collision_before"], handling["collision_after"]
                ):
                    raise RuntimeError("Whiteboard relocation not confirmed by PhysX")
            nav.move_to(
                [2.45 if task == "T2" else 2.3, 0.85 if handle else 1.12],
                speed=0.25,
                check_map=True,
            )
            rt.sync_base()
            rt.point_front_at_table((2.3, 1.60))
            rt.calibrate_wrist()
            phase("object_grasp")
            grip(False)
            cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            bounds = cache.ComputeWorldBound(
                rt.stage.GetPrimAtPath("/World/Props/" + expected)
            ).ComputeAlignedRange()
            center = (np.asarray(bounds.GetMin()) + np.asarray(bounds.GetMax())) / 2
            op, _ = evaluator.object.prim.get_world_pose()
            x, y = float(op[0]), float(op[1])
            if task == "T2":
                x, y = float(center[0]), float(center[1])
            z = float(center[2] - 0.006) if task == "T2" else 0.82
            if handle:
                _, cup_q = evaluator.object.prim.get_world_pose()
                cup_r = Rotation.from_quat(np.asarray(cup_q)[[1, 2, 3, 0]])
                handle_target = np.asarray(op) + cup_r.apply([0.067, 0, 0.044])
                x, y, z = map(float, handle_target)
                summary["handle_grasp_target"] = {
                    "collider": "/World/Props/MugBlue/MugBlueHandle0",
                    "world_tcp_m": [x, y, z],
                    "approach": "native handle, cup-body collisions remain enabled",
                }
            summary["truth_grasp_target"] = [x, y, z]
            if handle:
                _, ee_rotation = bridge._ee_world()
                hp, hq = bridge.hand_body.get_world_pose()
                hand_rotation = Rotation.from_quat(np.asarray(hq)[[1, 2, 3, 0]])
                ee_to_hand = ee_rotation.inv() * hand_rotation
                approach = -cup_r.apply([1.0, 0.0, 0.0])
                closing = np.array([0.0, 0.0, 1.0])
                hand_x = np.cross(closing, approach)
                desired_hand = Rotation.from_matrix(np.column_stack([hand_x, closing, approach]))
                side = desired_hand * ee_to_hand.inv()
                summary["handle_tool_calibration"] = {
                    "measured_ee_to_hand_matrix": ee_to_hand.as_matrix().tolist(),
                    "desired_physical_hand_matrix": desired_hand.as_matrix().tolist(),
                    "world_ee_target_quat_xyzw": side.as_quat().tolist(),
                }
                tcp_before, _ = bridge._ee_world()
                summary["handle_tool_calibration"]["ee_position_in_native_hand_m"] = (
                    hand_rotation.inv().apply(np.asarray(tcp_before) - np.asarray(hp)).tolist()
                )
                pre = np.asarray([x, y, z]) - approach * 0.08
                pose(pre.tolist(), side)
                _, actual_hand_q = bridge.hand_body.get_world_pose()
                actual_hand_r = Rotation.from_quat(np.asarray(actual_hand_q)[[1, 2, 3, 0]])
                summary["handle_tool_calibration"]["actual_closing_axis_world"] = (
                    actual_hand_r.apply([0, 1, 0]).tolist()
                )
                from isaacsim.core.utils.types import ArticulationAction

                start_width = np.asarray(rt.robot.get_joint_positions()[bridge.fingers]).copy()
                for fraction in np.linspace(0, 1, 80):
                    rt.robot.apply_action(
                        ArticulationAction(
                            joint_positions=start_width * (1 - fraction)
                            + np.array([0.04, 0.04]) * fraction,
                            joint_indices=bridge.fingers,
                        )
                    )
                    bridge._tick()
                wait(0.3)
                summary["handle_preshape_width_m"] = float(bridge.get_robot_state().gripper_width)
                summary["handle_grasp_target"][
                    "approach"
                ] = "radial from outside table front edge, physical tool +Z toward handle, fingers close along world Z across outer handle stem; native palm remains outside tabletop"
                bridge.cartesian_speed_limit_m_s = 0.04
                pose([x, y, z])
                grip(True)
                pose([x, y, 0.94])
                wait(0.6)
            else:
                pose([x, y, 0.92])
                bridge.cartesian_speed_limit_m_s = 0.08
                pose([x, y, z])
                grip(True)
                bridge.cartesian_speed_limit_m_s = 0.06
                pose([x, y, 0.92])
                wait(0.6)
            if not evaluator.object.verified_lift:
                raise RuntimeError("Real object held lift was not verified")
            phase("object_held")
            bp, _ = rt.base.get_world_pose()
            pose([float(bp[0]), float(bp[1]) + 0.3, 0.95])
            wait(0.8)
            if (
                expected.startswith("Mug")
                and not evaluator.samples[-1]["upright_within_10_degrees"]
            ):
                raise RuntimeError("Cup not upright before navigation")
            phase("loaded_room_transport")
            nav = HumanPaceNavigator(
                rt,
                deadline=deadline,
                frame_sink=frame,
                time_profile="quintic",
                target_acceleration_limit=0.3,
            )

            def egress_hook():
                bridge.physics_steps += 1
                if bridge.physics_steps % 6 == 0:
                    evaluator.sample()
                record()

            nav.physics_hook = egress_hook
            nav.build_map([expected])
            nav.move_to([2.3, 0.80], speed=0.4, check_map=True)
            nav.stop()
            drive(delivery_dock(task), True)
            rt.point_front_at_table((-1.35, 1.36))
            rt.calibrate_wrist()
            phase("workstation_docked")
            phase("object_release")
            bridge.cartesian_speed_limit_m_s = 0.06
            op, _ = evaluator.object.prim.get_world_pose()
            tcp, _ = bridge._ee_world()
            offset = np.asarray(op) - np.asarray(tcp)
            row = evaluator.samples[-1]["object"]
            lo = np.asarray(row["bbox_min"])
            hi = np.asarray(row["bbox_max"])
            body_to_bbox_center = (lo + hi) / 2 - np.asarray(op)
            desired = np.array(
                [
                    -1.35 - body_to_bbox_center[0],
                    (1.31 if handle else 1.36) - body_to_bbox_center[1],
                    0.751 - (lo[2] - op[2]),
                ]
            )
            target = desired - offset
            if handle:
                geometry_cache = UsdGeom.BBoxCache(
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
                collision_boxes = []
                for part in ["panda_hand", "panda_leftfinger", "panda_rightfinger"]:
                    prim = rt.stage.GetPrimAtPath("/World/OfficialRobot/" + part + "/collisions")
                    box = geometry_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    blo, bhi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
                    scope = "collision prim"
                    if (
                        not np.isfinite(np.r_[blo, bhi]).all()
                        or np.any(bhi < blo)
                        or np.max(np.abs(np.r_[blo, bhi])) > 100
                    ):
                        prim = rt.stage.GetPrimAtPath("/World/OfficialRobot/" + part)
                        box = geometry_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                        blo, bhi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
                        scope = "conservative complete native rigid-body geometry (collision extent proxy unavailable)"
                    if (
                        not np.isfinite(np.r_[blo, bhi]).all()
                        or np.any(bhi < blo)
                        or np.max(np.abs(np.r_[blo, bhi])) > 100
                    ):
                        raise RuntimeError(
                            "No finite native geometry bound for release clearance: "
                            + str(prim.GetPath())
                        )
                    collision_boxes.append(
                        {"path": str(prim.GetPath()), "scope": scope, "min": blo, "max": bhi}
                    )
                for bbox_y in [1.31, 1.30, 1.29, 1.28, 1.278, 1.276, 1.274, 1.272, 1.27]:
                    desired[1] = bbox_y - body_to_bbox_center[1]
                    target = desired - offset
                    delta = target - np.asarray(tcp)
                    extra = 0.0
                    for box in collision_boxes:
                        blo, bhi = box["min"] + delta, box["max"] + delta
                        if (
                            bhi[0] >= -2.905
                            and blo[0] <= -1.095
                            and bhi[1] >= 1.195
                            and blo[1] <= 2.005
                        ):
                            extra = max(extra, 0.770 - float(blo[2]))
                    if extra <= 0.035:
                        break
                if extra > 0.035:
                    raise RuntimeError(
                        "No safe low-release position within D; refusing a release higher than 35mm"
                    )
                extra = max(0.0, extra)
                target[2] += extra
                desired[2] += extra
                summary["handle_release_clearance"] = {
                    "selected_bbox_center_y": bbox_y,
                    "extra_release_height_m": extra,
                    "collision_boxes_before_lowering": [
                        {"path": q["path"], "min": q["min"].tolist(), "max": q["max"].tolist()}
                        for q in collision_boxes
                    ],
                    "criterion": "native palm/finger collision AABBs clear original desk top, including 10mm opening allowance; low release settles under real gravity",
                }
            if task == "T2":
                target[2] = max(float(target[2]), 0.774)
            summary["delivery_calibration"] = {
                "object_tcp_offset_m": offset.tolist(),
                "desired_body_origin_m": desired.tolist(),
                "tcp_target_m": target.tolist(),
                "desired_complete_bbox_center_xy": [-1.35, bbox_y if handle else 1.36],
            }
            pose([float(target[0]), float(target[1]), 0.90 if task == "T2" else 0.94])
            bridge.cartesian_speed_limit_m_s = 0.04
            pose(target.tolist())
            if handle:
                grip(False)
                wait(0.5)
                summary["cup_after_full_open"] = evaluator.samples[-1]
                # An elevated release can leave the lower finger propping up the ring.
                # Lower the already-open tool only within measured tabletop clearance.
                geometry_cache.Clear()
                allowed_down = 0.025
                for part in ["panda_hand", "panda_leftfinger", "panda_rightfinger"]:
                    prim = rt.stage.GetPrimAtPath("/World/OfficialRobot/" + part + "/collisions")
                    box = geometry_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    blo, bhi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
                    if np.any(bhi < blo) or np.max(np.abs(np.r_[blo, bhi])) > 100:
                        raise RuntimeError("Invalid actual open-tool geometry for unloading")
                    if bhi[0] >= -2.9 and blo[0] <= -1.1 and bhi[1] >= 1.2 and blo[1] <= 2.0:
                        allowed_down = min(allowed_down, max(0.0, float(blo[2]) - 0.752))
                summary["release_downward_unload_m"] = allowed_down
                if allowed_down > 0.001:
                    current_tcp, _ = bridge._ee_world()
                    unload = np.asarray(current_tcp)
                    unload[2] -= allowed_down
                    pose(unload.tolist())
                    wait(0.4)
                actual_tcp, _ = bridge._ee_world()
                lateral = np.asarray(actual_tcp) + np.array([-0.06, 0.0, 0.0])
                summary["handle_unthreading"] = {
                    "start_tick": bridge.physics_steps,
                    "motion_m": [-0.06, 0.0, 0.0],
                    "reason": "full measured 80mm open first, then pure-X sideways unthreading with no movement toward D front edge",
                }
                pose(lateral.tolist())
                wait(0.2)

                def recent_contact():
                    return [
                        r
                        for r in monitor.snapshot()["records"]
                        if r["step"] >= bridge.physics_steps - 12
                        and any(np.linalg.norm(q["impulse"]) > 1e-10 for q in r["points"])
                    ]

                remaining = recent_contact()
                if remaining:
                    cp, cq = evaluator.object.prim.get_world_pose()
                    cr = Rotation.from_quat(np.asarray(cq)[[1, 2, 3, 0]])
                    hp = np.asarray(cp) + cr.apply([0.047, 0, 0.044])
                    actual_tcp, actual_r = bridge._ee_world()
                    sign = 1.0 if actual_tcp[0] >= hp[0] else -1.0
                    turn = Rotation.from_euler("y", -sign * 40.0, degrees=True) * actual_r
                    pose(np.asarray(actual_tcp).tolist(), turn)
                    wait(0.5)
                    remaining = recent_contact()
                    summary["release_open_wrist_unhook"] = {
                        "tick": bridge.physics_steps,
                        "world_y_rotation_degrees": -sign * 40.0,
                        "remaining_force_records": len(remaining),
                        "reason": "rotate the already fully open hand sideways out of residual ring hook; upper finger remains above cup rim",
                    }
                if remaining:
                    lateral[0] -= 0.03
                    pose(lateral.tolist())
                    wait(0.2)
                    remaining = recent_contact()
                summary["handle_unthreading"].update(
                    finished_tick=bridge.physics_steps,
                    remaining_force_contact_records=len(remaining),
                )
                if remaining:
                    raise RuntimeError(
                        "Handle contact remained after measured full opening and pure-X sideways unthreading; stopped before radial withdrawal"
                    )
                lateral[1] -= 0.12
                pose(lateral.tolist())
                pose([float(lateral[0]), float(lateral[1]), 0.94])
            else:
                grip(False)
                pose([float(target[0]), float(target[1]), 0.90])
            wait(2.4)
        phase("final_delivery")
        summary["physics_evaluation"] = evaluator.result()
        summary["success"] = bool(summary["physics_evaluation"]["success"])
        summary["status"] = "passed" if summary["success"] else "failed_final_physics"
    except Exception as exc:
        summary.update(success=False, status="failed", error=str(exc))
    finally:
        if writer:
            writer.release()
        if nav:
            nav.stop()
        board = getattr(rt, "moving_whiteboard", None)
        if board:
            board.uninstall()
            audit.write("whiteboard_motion_trace.json", board.trace)
        if evaluator:
            summary["physics_evaluation"] = evaluator.result()
            audit.write("physics_samples.json", evaluator.samples)
        if rt and task == "T2" and summary.get("untargeted_yellow_initial"):
            yp, yq = yellow.get_world_pose()
            initial_yellow = np.asarray(summary["untargeted_yellow_initial"]["origin"])
            max_yellow_motion = max(
                (
                    float(
                        np.linalg.norm(
                            np.asarray(x["untargeted_yellow"]["origin"]) - initial_yellow
                        )
                    )
                    for x in states
                    if "untargeted_yellow" in x
                ),
                default=0.0,
            )
            summary["untargeted_yellow_final"] = {
                "origin": yp.tolist(),
                "quaternion_wxyz": yq.tolist(),
                "max_position_change_m": max_yellow_motion,
                "max_lift_m": max(
                    (
                        x["untargeted_yellow"]["origin"][2] - initial_yellow[2]
                        for x in states
                        if "untargeted_yellow" in x
                    ),
                    default=0.0,
                ),
                "untouched_within_5mm": max_yellow_motion <= 0.005,
            }
            if max_yellow_motion > 0.005:
                summary.update(success=False, status="failed_untargeted_yellow_moved")
        if monitor:
            audit.write("contacts.json", monitor.snapshot())
            monitor.close()
            if handle and evaluator:
                evidence = monitor.evidence(states, evaluator.object.initial[2])
                summary["handle_contact_evidence"] = evidence
                if not evidence["passed"] and summary["success"]:
                    summary.update(success=False, status="failed_handle_contact_validation")
        if bridge:
            bridge.stop()
        audit.write("state_every_tick.json", states)
        audit.write("navigation.json", navigations)
        audit.write("video_frame_ticks.json", video_frame_ticks)
        summary["wall_s_including_init"] = time.monotonic() - started
        audit.write("result.json", summary)
    return summary

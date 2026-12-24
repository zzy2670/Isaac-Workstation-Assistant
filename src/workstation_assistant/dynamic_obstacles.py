"""Step-coupled scripted movement of the L03 whiteboard.

Install only while bridge and navigator each increment bridge.physics_steps once
per world.step. This controller never steps the world or increments that counter.
"""

import math
import json
import numpy as np
from .validation import validate_decision

PANEL = "/World/ObstacleBlocker/WhiteboardPanel"


def advance(distance, speed, dt, target):
    """Advance a scalar displacement by one physics interval, clamped at target."""
    if not all(math.isfinite(float(x)) for x in (distance, speed, dt, target)):
        raise ValueError("Motion inputs must be finite")
    if distance < 0 or speed <= 0 or dt <= 0 or target <= 0 or distance > target:
        raise ValueError("Invalid motion inputs")
    result = distance + speed * dt
    return target if result >= target - 1e-12 * max(1.0, target) else result


def refresh_navigation(nav, controller, lookahead_m=0.10):
    """Refresh only whiteboard obstacle bounds, without advancing simulation.

    Actual geometry uses the current measured AABB; planning rectangles include
    the remaining positive-X motion up to lookahead_m.
    """
    path = "/World/ObstacleBlocker"
    lookahead_m = float(lookahead_m)
    if not math.isfinite(lookahead_m) or lookahead_m < 0:
        raise ValueError("Lookahead must be finite and nonnegative")
    box = controller.last_bbox
    links = nav.map_metadata.get("robot_link_envelopes")
    if not box or not isinstance(links, list) or not links:
        raise RuntimeError("Whiteboard bounds or robot link envelopes unavailable")
    lo = np.asarray(box["min"], dtype=float)
    hi = np.asarray(box["max"], dtype=float)
    if (
        lo.shape != (3,)
        or hi.shape != (3,)
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
        or np.any(hi < lo)
    ):
        raise RuntimeError("Invalid whiteboard bounds")
    remaining = float(controller.distance) - float(
        getattr(controller, "observed_progress", controller.progress)
    )
    clearance = float(nav.clearance)
    if (
        not math.isfinite(remaining)
        or remaining < -1e-4
        or not math.isfinite(clearance)
        or clearance < 0
    ):
        raise RuntimeError("Invalid motion progress or clearance")
    remaining = max(0.0, remaining)  # native float32 ray endpoint can overshoot by sub-micrometres
    obstacles = list(nav.static_obstacles)
    if sum(op == path for op, _, _ in obstacles) != 1:
        raise RuntimeError("Navigation map must contain exactly one whiteboard obstacle")
    predicted_hi = hi.copy()
    predicted_hi[0] += min(lookahead_m, max(0.0, remaining))
    rebuilt = []
    for link in links:
        llo = np.asarray(link["min_relative_xy_world_z"], dtype=float)
        lhi = np.asarray(link["max_relative_xy_world_z"], dtype=float)
        lp = link["path"]
        if (
            not lp
            or llo.shape != (3,)
            or lhi.shape != (3,)
            or not np.isfinite(llo).all()
            or not np.isfinite(lhi).all()
            or np.any(lhi < llo)
        ):
            raise RuntimeError("Invalid robot link envelope")
        if lhi[2] + clearance < lo[2] or llo[2] - clearance > hi[2]:
            continue
        rebuilt.append(
            (lo[:2] - lhi[:2] - clearance, predicted_hi[:2] - llo[:2] + clearance, path, lp)
        )
    if not rebuilt:
        raise RuntimeError("No robot link overlaps the whiteboard vertically")
    nav.static_obstacles = [
        (op, lo.copy(), hi.copy()) if op == path else (op, olo, ohi) for op, olo, ohi in obstacles
    ]
    nav.bounds = [entry for entry in nav.bounds if entry[2] != path] + rebuilt


class MovingWhiteboard:
    def __init__(self, rt, bridge, speed=1.0, distance=3.4):
        from pxr import Gf, UsdGeom

        self.rt, self.bridge = rt, bridge
        self.world = rt.world
        self.speed, self.distance = float(speed), float(distance)
        advance(0.0, self.speed, float(self.world.get_physics_dt()), self.distance)
        self._Gf, self._UsdGeom = Gf, UsdGeom
        prim = rt.stage.GetPrimAtPath("/World/ObstacleBlocker")
        if not prim or not prim.IsValid():
            raise RuntimeError("Missing whiteboard prim")
        self.prim = prim
        xf = UsdGeom.Xformable(prim)
        self.op = next(
            (x for x in xf.GetOrderedXformOps() if x.GetOpType() == UsdGeom.XformOp.TypeTranslate),
            None,
        )
        if self.op is None:
            self.op = xf.AddTranslateOp()
        self.original = tuple(float(x) for x in (self.op.Get() or Gf.Vec3d(0, 0, 0)))
        self.progress = 0.0
        self.started = False
        self.finished = False
        self.start_tick = None
        self.command_start_tick = None
        self.done_tick = None
        self.observed_progress = 0.0
        self.trace = []
        self.last_bbox = None
        self.on_after_step = []
        self._original_step = None
        self._wrapper = None

    def install(self):
        if self._original_step is not None:
            raise RuntimeError("Whiteboard controller already installed")
        self._original_step = self.world.step

        def wrapped(*args, **kwargs):
            moving = self.started and not self.finished
            if moving:
                dt = float(self.world.get_physics_dt())
                next_progress = advance(self.progress, self.speed, dt, self.distance)
                self.op.Set(
                    self._Gf.Vec3d(
                        self.original[0] + next_progress, self.original[1], self.original[2]
                    )
                )
                # Static USD colliders must receive every transform notice,
                # including ticks that the normal 10fps recorder would skip.
                if args:
                    args = (True,) + tuple(args[1:])
                else:
                    kwargs["render"] = True
            result = self._original_step(*args, **kwargs)
            if moving:
                self.progress = next_progress
                tick = int(self.bridge.physics_steps) + 1
                if self.command_start_tick is None:
                    self.command_start_tick = tick
                self._sample(tick, dt)
                if self.observed_progress > 1e-6 and self.start_tick is None:
                    self.start_tick = tick
                self.finished = self.observed_progress >= self.distance - 1e-4
                if self.finished:
                    self.done_tick = tick
                self.trace[-1]["done"] = self.finished
                for callback in tuple(self.on_after_step):
                    callback(self)
            return result

        self._wrapper = wrapped
        self.world.step = wrapped
        return self

    def uninstall(self):
        if self._original_step is not None:
            if self.world.step is not self._wrapper:
                raise RuntimeError("world.step wrapper was replaced; refusing to overwrite it")
            self.world.step = self._original_step
            self._original_step = self._wrapper = None

    def start(self):
        if self._original_step is None or self.started:
            raise RuntimeError("Install before starting; motion can start only once")
        self.started = True

    def _sample(self, tick, dt):
        import carb
        from omni.physx import get_physx_scene_query_interface

        U = self._UsdGeom
        box = (
            U.BBoxCache(
                0, [U.Tokens.default_, U.Tokens.render, U.Tokens.proxy, U.Tokens.guide], False, True
            )
            .ComputeWorldBound(self.prim)
            .ComputeAlignedRange()
        )
        self.last_bbox = {
            "min": [float(v) for v in box.GetMin()],
            "max": [float(v) for v in box.GetMax()],
        }
        transform = U.Xformable(self.prim).ComputeLocalToWorldTransform(0)
        world_position = [float(v) for v in transform.ExtractTranslation()]
        hits = []

        def collect(hit):
            if str(hit.collision) == PANEL:
                hits.append(
                    {
                        "collision": str(hit.collision),
                        "position": [float(v) for v in hit.position],
                        "distance_m": float(hit.distance),
                    }
                )
            return True

        get_physx_scene_query_interface().raycast_all(
            carb.Float3(self.progress - 0.3, -1.0, 1.1), carb.Float3(1.0, 0.0, 0.0), 0.6, collect
        )
        hits.sort(key=lambda h: h["distance_m"])
        if hits:
            actual_offset = hits[0]["position"][0] - getattr(self, "panel_reference_x", -0.04)
            self.observed_progress = actual_offset
            correction = actual_offset - self.progress
            self.last_bbox["min"][0] += correction
            self.last_bbox["max"][0] += correction
        robot_xy = [float(v) for v in self.rt.base.get_world_pose()[0][:2]]
        row = {
            "tick": tick,
            "dt_s": dt,
            "commanded_offset_m": self.progress,
            "world_position": world_position,
            "bbox": self.last_bbox,
            "panel_ray_hits": hits,
            "observed_offset_m": self.observed_progress,
            "robot_xy": robot_xy,
            "done": self.finished,
            "render_for_physics_sync": True,
            "physics_bbox": self.last_bbox,
        }
        if self.trace:
            previous = self.trace[-1]
            row["world_velocity_m_s"] = [
                (a - b) / dt for a, b in zip(world_position, previous["world_position"])
            ]
            if hits and previous["panel_ray_hits"]:
                row["panel_ray_velocity_m_s"] = [
                    (a - b) / dt
                    for a, b in zip(hits[0]["position"], previous["panel_ray_hits"][0]["position"])
                ]
        self.trace.append(row)


def probe_whiteboard():
    import carb
    from omni.physx import get_physx_scene_query_interface

    query = get_physx_scene_query_interface()

    def cast(origin_x):
        hits = []

        def collect(hit):
            hits.append(
                {
                    "collision": str(hit.collision),
                    "rigid_body": str(hit.rigid_body),
                    "distance_m": float(hit.distance),
                    "position": [float(v) for v in hit.position],
                }
            )
            return True

        query.raycast_all(
            carb.Float3(origin_x, -1.0, 1.1), carb.Float3(1.0, 0.0, 0.0), 0.6, collect
        )
        hits.sort(key=lambda value: value["distance_m"])
        raw = query.raycast_closest(
            carb.Float3(origin_x, -1.0, 1.1), carb.Float3(1.0, 0.0, 0.0), 0.6
        )
        closest = {}
        for key, value in raw.items():
            if key in ("position", "normal"):
                closest[key] = [float(v) for v in value]
            elif isinstance(value, (bool, int, float, str)) or value is None:
                closest[key] = value
            else:
                closest[key] = str(value)
        return {
            "origin": [origin_x, -1.0, 1.1],
            "direction": [1.0, 0.0, 0.0],
            "distance_m": 0.6,
            "hits": hits,
            "closest_raw_hit": closest,
            "whiteboard_panel_hit": any(x["collision"] == PANEL for x in hits),
        }

    return {"original_position": cast(-0.3), "cleared_position": cast(3.1)}


def verify_relocation(before, after):
    """Both rays must establish the change; ambiguity is a failed check."""
    return bool(
        before["original_position"]["whiteboard_panel_hit"]
        and not before["cleared_position"]["whiteboard_panel_hit"]
        and not after["original_position"]["whiteboard_panel_hit"]
        and after["cleared_position"]["whiteboard_panel_hit"]
    )


SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["wait", "resume", "report_error"]},
        "assistant_message": {"type": "string"},
        "claim_completed": {"type": "boolean"},
    },
    "required": ["action", "assistant_message", "claim_completed"],
    "additionalProperties": False,
}


def model_feedback(client, bridge, overview, audit, label, feedback, decision, utterance=""):
    observation = bridge.get_observation()
    pixels = np.asarray(overview.get_rgba(), dtype=np.uint8)[:, :, :3].copy()
    audit.image("obstacle/" + label + "_overview.png", pixels)
    if client is None:
        answer = {
            "action": "wait",
            "assistant_message": "白板挡住了通道，请帮忙移开。",
            "claim_completed": False,
        }
        audit.write("obstacle/" + label + "_response.json", answer)
        return answer
    prompt = (
        "You are the actual execution-feedback interface for a workstation robot. "
        "Image A is the CURRENT room overview; image B is the current wrist view. "
        "The navigation planner supplies real route feedback below. Treat blocked=true as no safe mapped path; "
        "wait and ask for human help instead of reporting delivery. "
        "A human statement alone never proves clearance: resume only when the new mapped route is available. "
        "No delivery or assembly has completed in this interaction. Describe the current state in concise Chinese. "
        "Return JSON matching "
        + json.dumps(SCHEMA, ensure_ascii=False)
        + "\nPending request: "
        + json.dumps(decision, ensure_ascii=False)
        + "\nActual route feedback: "
        + json.dumps({k: v for k, v in feedback.items() if k != "map"}, ensure_ascii=False)
        + "\nActual latest ASR: "
        + utterance
    )
    answer = client.complete_json(
        prompt, pixels, wrist_image=observation.wrist, schema=SCHEMA, max_tokens=512, temperature=0
    ).payload["json"]
    validate_decision(answer, SCHEMA)
    audit.write("obstacle/" + label + "_response.json", answer)
    return answer


def poll_clearance(nav, bridge, controller, *, max_steps=240, interval=3):
    """Advance physics one tick at a time and replan at the absolute polling cadence."""
    if interval < 1 or max_steps < 1:
        raise ValueError("Expected a positive polling interval and tick budget")
    checks = []
    for _ in range(max_steps):
        bridge._tick(render=(bridge.physics_steps + 1) % 6 == 0)
        if bridge.physics_steps % interval:
            continue
        error = None
        try:
            route = nav.plan([2.3, 0.8])
        except RuntimeError as exc:
            route = None
            error = str(exc)
        check = {
            "tick": bridge.physics_steps,
            "board_offset_m": controller.observed_progress,
            "board_done": controller.finished,
            "route": route,
            "blocked": route is None,
            "temporary_planning_error": error,
        }
        checks.append(check)
        if route is not None:
            return checks
    raise RuntimeError("No current safe path during whiteboard movement")


def handle_dynamic_blockage(
    rt,
    bridge,
    overview,
    client,
    audit,
    deadline,
    decision,
    frame_sink,
    utterance="我来移动白板，有路就继续。",
):
    """Install a moving collider and leave its step hook active for the outbound drive.

    Pass a transcript for spoken clearance, or use the scripted text cue.
    The episode owner uninstalls rt.moving_whiteboard on teardown.
    """
    from .navigation import HumanPaceNavigator

    nav = HumanPaceNavigator(
        rt,
        deadline=deadline,
        frame_sink=frame_sink,
        time_profile="quintic",
        target_acceleration_limit=3.0,
    )

    def observed_step():
        bridge.physics_steps += 1
        bridge.external_nav_tick_observer()

    nav.physics_hook = observed_step
    meta = nav.build_map()
    route = nav.plan([2.3, 0.8])
    initial = {"map": meta, "route": route, "blocked": route is None}
    audit.write("obstacle/dynamic_initial_map.json", initial)
    if route is not None:
        raise RuntimeError("Dynamic T5 did not begin blocked")
    before = probe_whiteboard()
    if not before["original_position"]["whiteboard_panel_hit"]:
        raise RuntimeError("Native initial whiteboard collider missing")
    answer = model_feedback(client, bridge, overview, audit, "blocked_dynamic", initial, decision)
    if answer["action"] != "wait" or answer["claim_completed"]:
        raise RuntimeError("Dynamic blocked task did not request human help")
    blocked_model_tick = bridge.physics_steps
    human_instruction_tick = bridge.physics_steps
    controller = MovingWhiteboard(rt, bridge, speed=1.0, distance=3.4).install()
    controller.panel_reference_x = next(
        x["position"][0]
        for x in before["original_position"]["hits"]
        if x["collision"].endswith("/WhiteboardPanel")
    )
    rt.moving_whiteboard = controller
    rt.dynamic_navigators = [nav]
    rt.prepared_outbound_nav = nav

    def update(c):
        if not c.trace[-1]["panel_ray_hits"]:
            raise RuntimeError("Moving native whiteboard collider was not observed by PhysX ray")
        for n in rt.dynamic_navigators:
            refresh_navigation(n, c)
        if c.finished:
            velocities = [
                x["panel_ray_velocity_m_s"][0] for x in c.trace if "panel_ray_velocity_m_s" in x
            ]
            if len(velocities) != len(c.trace) - 1 or any(abs(v - 1.0) > 0.001 for v in velocities):
                raise RuntimeError("Native PhysX whiteboard velocity was not continuous 1m/s")

    controller.on_after_step.append(update)
    controller.start()
    checks = poll_clearance(nav, bridge, controller)
    first_free = checks[-1]
    route = first_free["route"]
    audit.write("obstacle/dynamic_route_checks.json", checks)
    # No get_observation/world stepping here: the freshly rendered physical image
    # is frozen together with both actors throughout the actual model request.
    pixels = np.asarray(overview.get_rgba(), dtype=np.uint8)[:, :, :3].copy()
    wrist = np.asarray(rt.wrist.get_rgba(), dtype=np.uint8)[:, :, :3].copy()
    audit.image("obstacle/dynamic_recheck_overview.png", pixels)
    feedback = {k: v for k, v in first_free.items() if k != "route"}
    feedback["route"] = route
    prompt = (
        "You control the waiting workstation robot. A human is moving the blocking whiteboard continuously at 1m/s of simulation time; it has NOT necessarily reached its final position. Both robot and board are paused only during model inference. Resume as soon as a freshly collision-checked path is available; do not require the board to finish moving. No object delivery is complete. Return only JSON matching "
        + json.dumps(SCHEMA)
        + "\nPending actual request: "
        + json.dumps(decision, ensure_ascii=False)
        + "\nCurrent actual mapped route and moving-board state: "
        + json.dumps(feedback)
        + "\nHuman instruction: "
        + utterance
    )
    if client is None:
        resumed = {
            "action": "resume",
            "assistant_message": "通道已可通行，继续取物。",
            "claim_completed": False,
        }
    else:
        resumed = client.complete_json(
            prompt, pixels, wrist_image=wrist, schema=SCHEMA, max_tokens=512, temperature=0
        ).payload["json"]
    validate_decision(resumed, SCHEMA)
    audit.write("obstacle/dynamic_resume_response.json", resumed)
    result = {
        "initial_blocked": True,
        "wait_report_passed": True,
        "blocked_response": answer,
        "blocked_model_completed_tick": blocked_model_tick,
        "human_conditional_instruction_tick": human_instruction_tick,
        "clearance_is_scripted_human_intervention": True,
        "continuous_whiteboard_speed_m_s": 1.0,
        "requested_translation_m": [3.4, 0, 0],
        "collision_before": before,
        "first_path_available_tick": first_free["tick"],
        "first_path_available_board_offset_m": first_free["board_offset_m"],
        "model_resume_completed_tick": bridge.physics_steps,
        "board_offset_at_resume_m": controller.observed_progress,
        "board_done_at_resume": controller.finished,
        "rechecked_route_available": True,
        "resume_response": resumed,
        "resume_passed": resumed["action"] == "resume" and resumed["claim_completed"] is False,
        "clearance_instruction": utterance,
        "movement_time_basis": "simulation physics time; board and robot freeze during model requests",
        "dynamic_route_checks": checks,
    }
    audit.write("obstacle/handling.json", result)
    return result

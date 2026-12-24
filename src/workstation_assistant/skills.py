"""Run a calibrated sequence on an initialized Ridgeback + Franka scene."""

from math import isclose


def execute(bridge, evaluator, steps, navigator_factory, request_clearance):
    """Steps are (kind, value). Pose targets are base-frame XYZ + XYZW.

    For a drive, provide (goal_xy, carried_prop_names). Construct a navigator
    at each departure so that its arm reference matches the current grasp.
    request_clearance must wait for human intervention. Recheck the rebuilt
    collision map before moving. Every step shares the same physics clock.
    """
    if not isclose(bridge.world.get_physics_dt(), 1 / 60, rel_tol=1e-6):
        raise ValueError("Expected 60 Hz physics")

    def clock():
        bridge.physics_steps += 1
        if bridge.physics_steps % 6 == 0:
            evaluator.sample()

    def settle():
        for _ in range(126):
            bridge._tick()

    bridge.evaluation_hook = evaluator.sample
    evaluator.sample()
    for kind, value in steps:
        if kind == "drive":
            goal, carried = value
            nav = navigator_factory()
            nav.physics_hook = clock
            nav.build_map(carried)
            route = nav.plan(goal)
            if route is None:
                nav.stop()
                if request_clearance() is not True:
                    return {"physical_success": False, "reason": "blocked"}
                nav.build_map(carried)
                route = nav.plan(goal)
                if route is None:
                    return {"physical_success": False, "reason": "still blocked"}
            nav.follow(route, speed=0.30 if carried else 0.40)
            continue
        if kind == "check_assembly":
            settle()
            if not evaluator.result()["assembly_verified"]:
                return {"physical_success": False, "reason": "assembly failed"}
            continue
        if kind == "pose":
            feedback = bridge.execute_pose(bridge.completed_id + 1, value)
        elif kind == "grip" and type(value) is bool:
            feedback = bridge.execute_gripper(bridge.completed_id + 1, value)
        else:
            raise ValueError("Unknown or malformed skill")
        if feedback.status != "completed":
            bridge.stop()
            return {"physical_success": False, "reason": feedback.detail}
    settle()
    result = evaluator.result()
    return {"physical_success": bool(result["success"]), "evaluation": result}

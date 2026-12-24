# Live scene integration

Start Isaac Sim 5.1 before importing the bridge. The host supplies the workstation scene and calibrated skill waypoints. Use a fresh dialogue, evaluator and bridge on each reset. Run the scene at 60 Hz with NumPy, SciPy, PhysX, USD, the Isaac core and camera extensions available. Add the project src directory to PYTHONPATH.

The runtime object exposes world, stage, robot and base. The articulation under /World/OfficialRobot uses the two dummy_base_prismatic joints and Panda joints. The solver supplies forward and inverse kinematics. Initialize a front and wrist TimestampedCamera with a shared frame_clock dictionary. Props live under /World/Props. The scorer uses the original delivery rectangle in world metres, x from -1.51 to -1.19 and y from 1.20 to 1.52.

Use the following pattern for a blue cup trial. The caller supplies the utterances, model client, initialized scene objects, calibrated steps and human clearance callback. The model client accepts a prompt and front image with wrist_image, schema, temperature and max_tokens keywords. It returns an object with the decoded decision in payload["json"].

```python
from workstation_assistant.bridge import IsaacSceneBridge
from workstation_assistant.dialogue import Dialogue
from workstation_assistant.evaluation import MobileObjectEvaluator
from workstation_assistant.navigation import PlanarNavigator
from workstation_assistant.skills import execute

bridge = IsaacSceneBridge(rt.world, rt.robot, solver, front, wrist)
dialogue = Dialogue()
for text in utterances:
    obs = bridge.get_observation()
    decision = dialogue.turn(client, text, obs.agentview, obs.wrist)
    print(decision["assistant_message"])


def deliver(d):
    if (d["target_kind"] not in ("cup", "mug") or d["target_color"] != "blue"
            or d["destination"] != "D" or d["intent"] != "deliver"):
        raise ValueError("No calibrated skill for this decision")
    evaluator = MobileObjectEvaluator(rt, bridge, "MugBlue")
    return execute(bridge, evaluator, steps,
                   lambda: PlanarNavigator(rt, time_profile="quintic"),
                   request_clearance)


if decision["should_execute"]:
    completed = dialogue.dispatch(decision["revision"], deliver)
```

Each step is a pair. A pose takes base-frame XYZ in metres and a normalized XYZW quaternion. A grip takes True to close or False to open. A drive takes a goal XY and the list of carried prop names. The navigator uses planar joints, a 5 cm grid and conservative collision geometry. It can wait for a blocked route and rebuild the map after human clearance. Stop before changing the scene. A moving whiteboard needs a host event to halt motion and refresh the collision map.

For T3 use target_kind, container_color and destination slots. Configure contact reporting before simulation, pass a PlateBaseContactMonitor to the PlateBlue evaluator with assembly_delivery and exact_collision_relation enabled, and insert a check_assembly step after placing the banana and withdrawing. Close the monitor after the episode. A successful skill requires physical verification after retreat.

The portable adapter defaults to quintic Cartesian motion. The archived runner selected its profile per skill. Camera pairs supply RGB to the language planner. The optional local speech adapter accepts zh and en, with the recorded Mandarin fixture settings as the default.

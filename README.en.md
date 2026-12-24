# Isaac-Workstation-Assistant

[简体中文](README.md) · [Project site](https://zzy2670.github.io/Isaac-Workstation-Assistant/en.html) · [Three-camera replay](https://zzy2670.github.io/Isaac-Workstation-Assistant/viewer/?lang=en) · [Simulation video](media/demo_en.mp4)

Isaac-Workstation-Assistant is a language-guided mobile manipulation system for NVIDIA Isaac Sim 5.1. A Clearpath Ridgeback omnidirectional base carries a 7-DoF Franka Emika Panda arm between two workstations to fetch and deliver objects on spoken or written instructions.

The simulation advances at 60 Hz. All six recorded trials passed the placement and gripper withdrawal checks. Peak tilt ranged from 0.360° to 0.373° across the four mug deliveries.

[![Room views and close-ups of pickup, detours and clearance](media/hero_isaac_hri_en.gif)](media/demo_en.mp4)

## System architecture and room layouts

A vision-language model (VLM) identifies the object, container and destination from the instruction and camera images. The dialogue module holds the pending order. Before dispatch, the controller checks its revision and selects a calibrated grasp pose.

The base planner builds its map from scene collision geometry. The arm controller solves inverse kinematics at the current base pose. A separate evaluator reads rigid-body poses, gripper width and contacts to determine whether delivery succeeded.

[![Figure 1 Workstation and control flow in T4 L02, with a whiteboard inset from T5](media/fig1_embodied_workstation_architecture_en.png)](media/fig1_embodied_workstation_architecture_en.svg)

### Scene files and cameras

The [scene guide](scenes/README.md) lists the USDA layers, camera parameters and robot asset mount. The camera scenes retain the filenames used for recording.

| Layout | Base layer | Camera entry point | Use |
|---|---|---|---|
| L01 | `L01_cart.usda` | `L01_with_cameras.usda` | T4 cart detour |
| L02 | `L02_chair.usda` | `scene_with_cameras.usda` | Cart and chair, used to run T1, T2, T3 and T4 |
| L03 | `L03_blocked.usda` | `L03_with_cameras.usda` | T5 whiteboard blockage and clearance |
| L04 | `L04_plated.usda` | `L04_with_cameras.usda` | Preloaded plate for isolated transport checks |

The archive indexes T3 by task name alone. The full sequence starts with the banana beside the plate and verifies placement before the robot lifts the loaded plate.

| Camera | View | Use |
|---|---|---|
| `overview` | Room panorama | Compare the route with obstacle positions and docking points |
| `front` | Oblique view of the tabletop | Distinguish colors and inspect placement |
| `wrist` | Orthographic view that follows the hand | Inspect finger alignment with the handle or plate rim |

The virtual wrist camera sits 0.50 m above the tool center point (TCP) and covers 0.45 m × 0.3375 m. All three views share a simulation tick. The VLM receives the tabletop and wrist RGB images.

### Room views and manipulation keyframes for all five tasks

[![Figure 6 T1 mug selection, T2 revised highlighter order, T3 loading and delivering the plate, T4 detours in two layouts and T5 whiteboard clearance](media/fig6_five_scenarios_panoramic_matrix_en.png)](media/fig6_five_scenarios_panoramic_matrix_en.svg)

## Clarification and order revisions before dispatch

Typed instructions go directly to the dialogue module. The local [faster-whisper adapter](src/workstation_assistant/asr.py) transcribes recordings in Mandarin (`zh`) or English (`en`). The benchmark used prerecorded Mandarin speech.

Each request contains the latest instruction, dialogue history, previous pending order and two current images. The [decision schema](configs/decision.schema.json) requires nine fields. Unresolved string slots remain empty.

| JSON field | Type | Meaning |
|---|---|---|
| `status` | string | `needs_clarification`, `ready`, `not_found`, `wait` or `cancelled` |
| `intent` | string | Deliver directly or assemble before delivery |
| `target_kind` | string | Object class, such as a mug, highlighter or banana |
| `target_color` | string | Color of the requested object |
| `container_color` | string | Plate color in T3 |
| `destination` | string | Marked desk delivery zone `D` |
| `revision` | integer | Nonnegative order revision |
| `assistant_message` | string | Clarification or confirmation message |
| `should_execute` | boolean | Permission to dispatch this decision |

### T1 color clarification and recall

Both a blue and a white mug are visible. The first decision retains destination `D` and asks which color to fetch. The answer fills `target_color` at revision 0.

A later question about the mug color retrieves `blue` from dialogue memory. The recall response sets `should_execute` to `false`.

### T2 replacing a pending order

The yellow highlighter is ready for dispatch when the user switches to pink. The order advances from revision 0 to 1. Under a single lock, [dispatch](src/workstation_assistant/dialogue.py) checks the revision, `ready` status, execution permission and required slots before locking the order. A request carrying revision 0 now fails.

![T2 pickup of the pink highlighter after the revision](media/revision_guard_pickup_en.gif)

The 60 Hz trace shows a peak lift of **176.17 mm** for the pink highlighter. Relative to its starting position, the yellow highlighter had a maximum and final displacement of **0.0003424 mm**, below 0.001 mm.

[![Figure 2 Decision transitions, pink highlighter trajectory and yellow highlighter displacement](media/fig2_dialogue_revision_and_zero_disturbance_en.png)](media/fig2_dialogue_revision_and_zero_disturbance_en.svg)

## Configuration-space planning and recovery from blockage

For each obstacle, the [navigator](src/workstation_assistant/navigation.py) selects robot link bounding boxes that overlap its height range. It inflates the obstacle by their horizontal extents and a 25 mm clearance margin.

[A*](src/workstation_assistant/grid.py) searches an eight-connected occupancy grid with 5 cm cells. The planner tests entire line segments between waypoints for intersection with the inflated rectangles.

### T4 outbound and loaded return routes

In L01 the base passes a cart on its way to the pickup table. An office chair narrows the passage in L02. Each layout has separate plans for the empty outbound leg and the loaded return. The return dock places the delivery zone within reach of the arm.

![Detours around a cart and chair and online replanning as the whiteboard moves](media/panorama_navigation_recovery_en.gif)

### T5 whiteboard clearance

A script simulates a person moving the whiteboard along the X axis. While the base waits, the controller updates the board’s collision bounds and repeats the path search.

| Physics tick | Observation and response |
|---:|---|
| 12 | The board blocks the passage and the initial search fails. |
| 32 | The assistant asks for help and the base remains stationary. |
| 219 | The grid search finds a path after about 3.117 m of board travel. |
| 223 | The base starts along the new route. |
| 236 | The whiteboard comes to rest. |

[![Figure 3 Round trips in both T4 layouts and the recovery sequence in T5](media/fig3_grid_astar_navigation_and_recovery_en.png)](media/fig3_grid_astar_navigation_and_recovery_en.svg)

## Contact sequences and synchronized camera views

### Handle grasp and loaded motion

The [contact recorder](src/workstation_assistant/manipulation_contacts.py) separates handle and cup body contacts by collider name and discards points with negligible impulse. The handle check requires simultaneous contact by both fingers for 18 consecutive ticks, at least 95% coverage during loaded travel and no contact with the mug body while held.

A separate mount check verifies the fixed joints between the chassis and arm base before filtering that rigid-body pair. The fingers and objects retain their collision shapes.

The arm solves for joint angles at the requested pose. Quintic interpolation gives zero velocity and acceleration at both endpoints. For segmented base motion, speed and acceleration limits set the duration of each leg to control tilt at starts and stops.

### T3 loading and delivering the plate

| Phase | Tick | Observation |
|---|---:|---|
| `initial_separated` | 6 | The banana and blue plate start apart. |
| `banana_place` | 1275 | The gripper holds the banana and begins placement. |
| `assembly_verified` | 3313 | The gripper has withdrawn and the plate supports the banana. |
| `plate_grasp` | 3319 | The arm approaches the rim. |
| `loaded_room_transport` | 5249 | The base is ready to return with the loaded plate. |
| `workstation_docked` | 6531 | The robot docks at the delivery desk. |

The controller corrects the placement target using the measured offset between the banana and the TCP. The evaluator checks the banana’s outline in the plate frame, clearance above the plate floor and physical contact with the floor.

The banana rose **160.17 mm** before placement. The loaded plate rose **201.54 mm**. The first value uses the banana’s peak height before assembly. The second measures the change in height of the plate origin from its initial position.

### Image capture and physics ticks

![Three views, base path and mug tilt in T4 L02](media/tricamera_navigation_delivery_en.gif)

In the T4 L02 animation, the base trajectory and mug tilt advance at physics ticks. The three views hold their last images between exposures. Separate tick labels identify the camera and telemetry samples.

Figure 4 follows T1 L02. The wrist view is occluded at tick 429 and shows the handle between the fingers at tick 1916. The base is still beside the pickup table at tick 2813. By tick 6296 the mug rests in the delivery zone.

[![Figure 4 Three camera views aligned with 60 Hz mug height and base speed](media/fig4_tricamera_kinematics_alignment_en.png)](media/fig4_tricamera_kinematics_alignment_en.svg)

## 60 Hz benchmarks and placement checks

### Elapsed time by phase for six closed-loop trials

Times are in seconds. The phase boundaries are the first scene observation, start of loaded travel and docking. Acquisition includes outbound travel, any wait for clearance and pickup. The last interval includes placement, withdrawal and final checks.

| Trial | Startup | Acquisition | Transit | After docking | Total |
|---|---:|---:|---:|---:|---:|
| T1 L02 | 17.766 | 46.375 | 24.562 | 43.032 | 131.735 |
| T2 L02 | 19.094 | 26.562 | 16.594 | 37.109 | 99.359 |
| T3 | 19.688 | 110.391 | 23.250 | 44.828 | 198.157 |
| T4 L01 | 23.563 | 58.406 | 19.985 | 42.781 | 144.735 |
| T4 L02 | 24.719 | 49.390 | 27.781 | 45.672 | 147.562 |
| T5 L03 | 25.969 | 68.000 | 21.406 | 42.781 | 158.156 |

Median elapsed wall time was **146.1485 s**, including initialization and model waits incurred during each run. Dividing the physics tick count by 60 gives simulated time.

### Model calls and physical measurements

| Trial | New VLM calls | Wait (s) | Peak lift (mm) | Peak loaded mug tilt |
|---|---:|---:|---:|---:|
| T1 L02 | 1 | 5.625 | 157.76 | 0.363° |
| T2 L02 | 1 | 19.359 | 176.17 | — |
| T3 | 2 | 24.125 | 201.54 | — |
| T4 L01 | 1 | 5.218 | 144.23 | 0.360° |
| T4 L02 | 1 | 5.640 | 157.76 | 0.363° |
| T5 L03 | 3 | 15.813 | 143.88 | 0.373° |

The nine new calls took **75.780 s** in total. Reused dialogue turns are excluded from these counts. The T3 row gives plate lift. The tilt column uses every 60 Hz sample during loaded mug transport.

[![Figure 5 Elapsed time by phase, loaded mug tilt and post-placement samples](media/fig5_benchmark_timing_and_cup_stability_en.png)](media/fig5_benchmark_timing_and_cup_stability_en.svg)

### Delivery zone and stability criteria

The [evaluator](src/workstation_assistant/evaluation.py) samples every six physics ticks. The last 120 ticks span two seconds, giving 21 observations at 10 Hz including both endpoints. Each observation must satisfy the applicable criteria.

| Check | Criterion |
|---|---|
| Delivery | The full horizontal bounding box lies within world X ∈ [−1.51, −1.19] m and Y ∈ [1.20, 1.52] m. |
| Table support | The bottom of the bounding box is at 0.744–0.775 m. |
| Withdrawal | Gripper width is at least 75 mm and the TCP clears the object top by at least 60 mm. |
| Pose | Each pose is within 5 mm and 0.05 rad of the final pose. |
| Mug | The mug axis remains within 10° of vertical. |
| T3 | The plate supports the banana inside its rim. Both bodies pass the pose check. |

## Repository layout and usage

### Offline three-camera replay

Open the [local viewer](viewer/index.html?lang=en). Its 51 synchronized sets contain 153 images across six trials. Playback shows five sets per second. The original tick spacing varies between phases.

- In T2, compare `revision` and `target_color` for the two color choices.
- Select `assembly_verified` in T3 to inspect the banana and fingers before the plate grasp.
- In T5, compare the board’s position relative to the pickup table before and after the path opens.

### Offline verification and route checks

Run these commands from the repository root with Git and Python 3.11 or 3.12. The verifier runs unit tests, recomputes archived measurements and checks the site and media files.

```sh
python -m pip install numpy scipy Pillow
python scripts/verify_repo.py
python scripts/run_episode.py --scene L02 --task T1 --dry-run
python scripts/run_episode.py --scene L02 --task T2 --dry-run
python scripts/run_episode.py --scene L02 --task T3 --dry-run
python scripts/run_episode.py --scene L01 --task T4 --dry-run
python scripts/run_episode.py --scene L02 --task T4 --dry-run
python scripts/run_episode.py --scene L03 --task T5 --dry-run
```

`--dry-run` reads archived decisions and maps, checks the task and scene pairing and prints the target and planned routes. T3 starts at the pickup table. T5 also checks that the initial whiteboard position blocks the route.

Start the local site and open [localhost:8000](http://localhost:8000/en.html).

```sh
python -m http.server 8000 --directory docs
```

### Running with Isaac Sim 5.1

Mount the NVIDIA assets as described in the [scene guide](scenes/README.md), preserving the robot USD dependencies. The stage expects this path.

```text
scenes/official_assets/Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd
```

Use the Isaac Sim 5.1 Python environment with NumPy, SciPy, Pillow and OpenCV. The runner reuses recorded language decisions and executes the physical actions in the current simulation. Choose a fresh output directory for each run.

```sh
python scripts/run_episode.py --scene L02 --task T3 --output runs/plate
python scripts/run_episode.py --scene L03 --task T5 --output runs/board
```

Inspect `result.json` for completion status and `navigation.json` for the route history. Compare `state_every_tick.json` with `physics_samples.json` to relate per-tick motion to placement observations.

For new instructions, implement `complete_json` as shown in the [model integration example](configs/README.md). Pass the text and two current images to `Dialogue.turn`. Speech input also requires `faster-whisper` and a local model directory.

### Base speed and acceleration sweep

In PowerShell, add `src` to the module search path. This sweep pairs two speeds (m/s) with two accelerations (m/s²) and uses mug tilt as a proxy for spill risk.

```powershell
$env:PYTHONPATH = "$((Resolve-Path src).Path);$env:PYTHONPATH"
python -m workstation_assistant.speed_sweep --mode cup --layout L02 --speed 0.5 0.8 --acceleration 1.0 2.0 --out runs/sweep
```

### Code and data

```text
Isaac-Workstation-Assistant/
├── src/workstation_assistant/
│   ├── __init__.py                 Package entry point
│   ├── asr.py                      Local speech recognition
│   ├── banana_plate_geometry.py    Banana outline and plate support geometry
│   ├── bridge.py                   Camera observations and arm control
│   ├── contact_diagnostics.py      Contact and impulse logging
│   ├── dialogue.py                 Dialogue memory and order locking
│   ├── dynamic_obstacles.py        Whiteboard motion and clearance checks
│   ├── episode_runner.py           Task dispatch and simulation
│   ├── evaluation.py               Grasp, assembly and placement checks
│   ├── grid.py                     Eight-connected grid search
│   ├── manipulation_contacts.py    Mount filtering and grasp contacts
│   ├── metrics.py                  Tilt and final stability
│   ├── navigation.py               Configuration space and base control
│   ├── planner.py                  VLM decision interface
│   ├── scene_runtime.py            Stage loading, stepping and cameras
│   ├── skills.py                   Pick, place and drive sequences
│   ├── speed_sweep.py              Loaded motion parameter sweep
│   ├── timestamped_camera.py       Camera exposure timestamps
│   ├── types.py                    Observation and action types
│   └── validation.py               Decision validation
├── scenes/
│   ├── *.usda
│   └── README.md
├── configs/
│   ├── decision.schema.json
│   └── README.md
├── scripts/
│   ├── run_episode.py
│   ├── verify_repo.py
│   ├── verify_hri_trials.py
│   ├── build_publication_figures.py
│   ├── build_scenario_matrix.py
│   └── build_animations.py
├── benchmarks/
│   ├── README.md
│   ├── trials.csv
│   ├── trials.json
│   ├── motion.csv
│   ├── kinematics.csv
│   └── maps.json
├── tests/
├── media/
├── viewer/
└── docs/
```

Join the [trial table](benchmarks/trials.csv) to [dialogue and release observations](benchmarks/trials.json) by trial ID. The [motion trace](benchmarks/motion.csv) uses WXYZ quaternions. Match [base and highlighter positions](benchmarks/kinematics.csv) by trial ID and tick. The [maps](benchmarks/maps.json) contain obstacle bounds and route waypoints.

### Rebuilding figures and animations

The builders read the included videos, replay frames and traces. They use Microsoft YaHei, Arial and DejaVu Sans. Set `FONT_DIR` to select a font directory for the animation builder.

```sh
python -m pip install matplotlib numpy "Pillow>=9.1" opencv-python
python scripts/build_publication_figures.py
python scripts/build_scenario_matrix.py
python scripts/build_animations.py
```

## License and credits

Maintained by zzy2670. Original code is available under the [MIT license](LICENSE). The early baseline used [Show-Harness](https://github.com/showlab/Show-Harness). Recordings were made in [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim). Upstream software, scene assets and recordings retain their respective licenses.

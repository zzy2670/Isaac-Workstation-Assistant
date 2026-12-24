"""Offline checks for moving obstacles, grasp evidence, and 60 Hz speed trials."""

import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from workstation_assistant.dynamic_obstacles import (
    advance,
    poll_clearance,
    refresh_navigation,
    verify_relocation,
)
from workstation_assistant.manipulation_contacts import (
    banana_placement_target,
    handle_evidence,
)
from workstation_assistant.speed_sweep import main, measure_motion, navigation_tick


class WhiteboardTests(unittest.TestCase):
    def test_constant_speed_and_clamping(self):
        x = 0
        for _ in range(204):
            x = advance(x, 1, 1 / 60, 3.4)
        self.assertEqual(x, 3.4)
        self.assertEqual(advance(x, 1, 1 / 60, 3.4), x)
        for speed in (0, -1, math.nan):
            with self.assertRaises(ValueError):
                advance(0, speed, 1 / 60, 3.4)

    def test_lookahead_only_for_planning(self):
        path = "/World/ObstacleBlocker"
        other = ([0, 0], [1, 1], "/World/ObstacleCart", "base")
        nav = SimpleNamespace(
            clearance=0.025,
            bounds=[other, (None, None, path, "arm")],
            static_obstacles=[(path, None, None)],
            map_metadata={
                "robot_link_envelopes": [
                    dict(
                        path=name,
                        min_relative_xy_world_z=[-0.4, -0.3, z],
                        max_relative_xy_world_z=[0.3, 0.2, z + 0.5],
                    )
                    for name, z in (("base", 0.1), ("arm", 2))
                ]
            },
        )
        board = SimpleNamespace(
            last_bbox=dict(min=[1, 0, 0], max=[1.1, 2, 1.9]),
            distance=3.4,
            progress=3.4,
            observed_progress=3.36,
        )
        refresh_navigation(nav, board)
        self.assertEqual(len(nav.bounds), 2)
        self.assertIs(nav.bounds[0], other)
        lo, hi, _, link = nav.bounds[1]
        self.assertEqual(link, "base")
        np.testing.assert_allclose(lo, [0.675, -0.225])
        np.testing.assert_allclose(hi, [1.565, 2.325])
        np.testing.assert_allclose(nav.static_obstacles[0][2], [1.1, 2, 1.9])

    def test_replan_while_board_is_moving(self):
        board = SimpleNamespace(observed_progress=0, finished=False)
        bridge = SimpleNamespace(physics_steps=32)

        def tick(render):
            bridge.physics_steps += 1
            board.observed_progress += 1 / 60

        bridge._tick = tick
        route = [[0, 0], [2.3, 0.8]]
        nav = Mock()
        nav.plan.side_effect = [RuntimeError("blocked goal"), None, route]
        checks = poll_clearance(nav, bridge, board)
        self.assertEqual([row["tick"] for row in checks], [33, 36, 39])
        self.assertEqual(checks[-1]["route"], route)
        self.assertFalse(checks[-1]["board_done"])
        nav.plan.side_effect = None
        nav.plan.return_value = None
        with self.assertRaises(RuntimeError):
            poll_clearance(nav, bridge, board, max_steps=5)

    def test_relocation_requires_both_rays(self):
        def probe(left, right):
            return {
                "original_position": {"whiteboard_panel_hit": left},
                "cleared_position": {"whiteboard_panel_hit": right},
            }

        before = probe(True, False)
        self.assertTrue(verify_relocation(before, probe(False, True)))
        self.assertFalse(verify_relocation(before, probe(True, True)))
        self.assertFalse(verify_relocation(before, probe(False, False)))


class ManipulationTests(unittest.TestCase):
    def test_banana_grasp_offset(self):
        result = banana_placement_target(
            [2, 1, 0.75], [2.2, 1.1, 0.8], [2.21, 1.12, 0.83]
        )
        np.testing.assert_allclose(result, [1.935, 1.02, 0.8005])
        with self.assertRaises(ValueError):
            banana_placement_target(
                [2, 1, 0.75], [2.2, math.nan, 0.8], [2.21, 1.12, 0.83]
            )

    def test_two_fingers_on_handle_with_no_body_support(self):
        states = [
            dict(
                tick=t,
                phase="loaded_room_transport",
                holding=True,
                object={"origin": [0, 0, 0.81]},
            )
            for t in range(20)
        ]
        records = [
            dict(
                step=t,
                actor0="/World/OfficialRobot/panda_" + side + "finger",
                collider1="/World/Props/MugBlue/MugBlueHandle0",
                points=[dict(impulse=[0.01, 0, 0])],
            )
            for t in range(20)
            for side in ("left", "right")
        ]
        snapshot = dict(records=records, callback_count=20, overflow=False, errors=[])
        records[0]["points"][0]["impulse"] = [0, 0, 0]
        result = handle_evidence(snapshot, states, 0.75)
        self.assertTrue(result["passed"])
        self.assertEqual(result["transport_both_handle_contact_fraction"], 0.95)
        stationary = [dict(row, phase="object_held") for row in states]
        self.assertFalse(handle_evidence(snapshot, stationary, 0.75)["passed"])
        records.append(dict(records[-1], collider1="/World/Props/MugBlue/MugBlueBody"))
        self.assertFalse(handle_evidence(snapshot, states, 0.75)["passed"])
        records.pop()
        snapshot["overflow"] = True
        self.assertFalse(handle_evidence(snapshot, states, 0.75)["passed"])


class SpeedTests(unittest.TestCase):
    def test_loss_between_evaluation_samples_stops_travel(self):
        bridge = SimpleNamespace(physics_steps=6)
        evaluator = Mock()
        evaluator.object.holding = True

        def record():
            evaluator.object.holding = False

        with self.assertRaisesRegex(RuntimeError, "holding lost"):
            navigation_tick(bridge, evaluator, "cup", record)
        self.assertEqual(bridge.physics_steps, 7)
        evaluator.sample.assert_not_called()
        navigation_tick(bridge, None, "empty", lambda: None)
        self.assertEqual(bridge.physics_steps, 8)

    def test_between_frame_tilt_and_measured_acceleration(self):
        rows = [
            dict(
                tick=t,
                base_xy=[t * t / 7200, 0],
                object={"quaternion_wxyz": [1, 0, 0, 0]},
            )
            for t in range(7)
        ]
        angle = math.radians(6)
        rows[3]["object"]["quaternion_wxyz"] = [math.cos(angle), 0, math.sin(angle), 0]
        result = measure_motion(rows)
        self.assertAlmostEqual(result["raw_peak_acceleration_m_s2"], 1.0)
        self.assertAlmostEqual(result["peak_speed_m_s"], 11 / 120)
        self.assertAlmostEqual(result["peak_tilt_deg"], 12.0)
        self.assertEqual(result["peak_tilt_tick"], 3)
        self.assertTrue(result["spill_risk"])
        self.assertNotIn("spill_risk", measure_motion(rows, cup=False))
        del rows[3]
        with self.assertRaises(ValueError):
            measure_motion(rows)

    def test_sweep_reports_failed_process_and_keeps_remaining_trials(self):
        def launch(command, check):
            out = Path(command[command.index("--out") + 1])
            if out.name == "trial_001":
                return SimpleNamespace(returncode=1)
            out.mkdir()
            (out / "result.json").write_text(
                json.dumps(dict(status="passed", success=True))
            )
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as folder, patch(
            "subprocess.run", side_effect=launch
        ):
            root = Path(folder) / "output"
            result = main(
                ["--speed", ".4", ".8", "--acceleration", "1", "2", "--out", str(root)]
            )
            self.assertEqual(result, 1)
            rows = json.loads((root / "sweep.json").read_text())
            self.assertEqual(
                [
                    (r["requested_speed_m_s"], r["requested_acceleration_m_s2"])
                    for r in rows
                ],
                [(0.4, 1), (0.4, 2), (0.8, 1), (0.8, 2)],
            )
            self.assertEqual([r["success"] for r in rows], [True, False, True, True])

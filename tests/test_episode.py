"""Offline checks for benchmark dispatch, scene selection and world coordinates."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from workstation_assistant import episode_runner as runner
from workstation_assistant.scene_runtime import SceneRuntime


class EpisodeTests(unittest.TestCase):
    def test_six_offline_routes(self):
        cases = [
            ("T1", "L02", "MugBlue"),
            ("T2", "L02", "PenPink"),
            ("T3", "L02", "PlateBlue"),
            ("T4", "L01", "MugBlue"),
            ("T4", "L02", "MugBlue"),
            ("T5", "L03", "MugBlue"),
        ]
        with patch.object(runner, "_simulate") as simulate:
            paths = {}
            for task, layout, expected in cases:
                with self.subTest(task=task, layout=layout):
                    plan = runner.run_episode(task, layout, dry_run=True)
                    self.assertEqual(plan["target"], expected)
                    self.assertNotIn("success", plan)
                    routes = plan["routes"]
                    self.assertEqual(routes["return"][0], [2.3, 0.8])
                    if task == "T3":
                        self.assertNotIn("outbound", routes)
                        self.assertEqual(
                            plan["skills"],
                            [
                                "assemble_banana",
                                "lift_plate",
                                "carry_to_workstation",
                                "place_plate",
                            ],
                        )
                    else:
                        self.assertEqual(routes["outbound"][-1], routes["return"][0])
                    if task == "T4":
                        paths[layout] = routes
                    if task == "T5":
                        self.assertTrue(0 < routes["whiteboard_shift_m"] < 3.4)
            simulate.assert_not_called()
        for leg in ("outbound", "return"):
            self.assertNotEqual(paths["L01"][leg], paths["L02"][leg])

    def test_stale_marker_ticket(self):
        order = runner.pending_order("T2", "L02")
        motion = Mock()
        with self.assertRaises(ValueError):
            order.dispatch(0, motion)
        motion.assert_not_called()
        order.dispatch(1, motion)
        self.assertEqual(motion.call_args.args[0]["target_color"], "pink")

    def test_reject_wrong_layout_and_preplated_scene(self):
        with self.assertRaises(ValueError):
            runner.run_episode("T5", "L02", dry_run=True)
        with self.assertRaises(ValueError):
            runner.run_episode("T3", ROOT / "scenes/L04_with_cameras.usda", dry_run=True)

    def test_missing_asset_never_starts_simulator(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, "_simulate") as simulate:
            path = Path(temp) / runner.SCENES["L01"]
            path.write_bytes((ROOT / "scenes" / path.name).read_bytes())
            with self.assertRaisesRegex(FileNotFoundError, "ridgeback_franka"):
                runner.run_episode("T4", path)
            simulate.assert_not_called()

    def test_live_failure_propagates_through_dispatch(self):
        with patch.object(runner, "ROBOT", ROOT / "LICENSE"), patch.object(
            runner, "_simulate", return_value={"status": "failed", "success": False}
        ) as simulate:
            result = runner.run_episode("T1", "L02")
        simulate.assert_called_once()
        self.assertFalse(result["success"])
        self.assertEqual(result["target"], "MugBlue")

    def test_cli_camera_path(self):
        command = [
            sys.executable,
            "-B",
            "scripts/run_episode.py",
            "--task",
            "T2",
            "--scene",
            "scenes/scene_with_cameras.usda",
            "--dry-run",
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, check=True)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["revision"], 1)
        self.assertEqual(plan["routes"]["return"][-1], [-1.65, 1.0])


class SceneRuntimeTests(unittest.TestCase):
    def test_base_pose_refreshed_for_ik(self):
        rt = SceneRuntime.__new__(SceneRuntime)
        rt.base, rt.solver = Mock(), Mock()
        pose = ([2.45, 1.12, 0.7], [1, 0, 0, 0])
        rt.base.get_world_pose.return_value = pose
        rt.sync_base()
        rt.solver.get_kinematics_solver().set_robot_base_pose.assert_called_once_with(*pose)

    def test_wrist_camera_is_calibrated_relative_to_tcp(self):
        rt = SceneRuntime.__new__(SceneRuntime)
        rt.wrist, rt.solver, rt.base = Mock(), Mock(), Mock()
        rt.base.get_world_pose.return_value = ([0, 0, 0], [1, 0, 0, 0])
        rt.solver.compute_end_effector_pose.return_value = (np.array([2.3, 1.3, 0.98]), None)
        rt.calibrate_wrist()
        np.testing.assert_allclose(rt.wrist.set_world_pose.call_args.args[0], [2.3, 1.3, 1.48])
        rt.wrist.set_clipping_range.assert_called_once_with(0.46, 1000.0)
        self.assertEqual(rt.camera_configuration["wrist_span_m"], [0.45, 0.3375])


if __name__ == "__main__":
    unittest.main()

import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from verify_hri_trials import verify_stability
from workstation_assistant.dialogue import Dialogue, SCHEMA
from workstation_assistant.metrics import stable, tilt_deg
from workstation_assistant.skills import execute


def decision(color="", revision=0, kind="cup"):
    return dict(
        status="ready" if color else "needs_clarification",
        target_kind=kind,
        target_color=color,
        container_color="",
        destination="D",
        intent="deliver",
        revision=revision,
        assistant_message="",
        should_execute=bool(color),
    )


class DialogueTests(unittest.TestCase):
    def test_memory(self):
        d = Dialogue()
        d.record("My cup", decision())
        with self.assertRaises(ValueError):
            d.dispatch(0, self.fail)

        def complete(prompt, front, wrist_image, **kw):
            self.assertIn("My cup", prompt)
            self.assertEqual((front, wrist_image), (1, 2))
            return SimpleNamespace(payload={"json": decision("blue")})

        d.turn(SimpleNamespace(complete_json=complete), "Blue", 1, 2)
        self.assertEqual(d.recall(), "blue")
        self.assertFalse(d.dispatch(0, lambda _: {"physical_success": 1}))

    def test_redispatch(self):
        d = Dialogue()
        d.record("Yellow", decision("yellow", 0, "highlighter"))
        with self.assertRaises(ValueError):
            d.record("Pink", decision("pink", 0, "highlighter"))
        d.record("Pink", decision("pink", 1, "highlighter"))
        with self.assertRaises(ValueError):
            d.dispatch(0, self.fail)
        d.history[-1]["model_decision"]["target_color"] = "yellow"
        calls = []

        def run(data):
            calls.append(data["target_color"])
            return {"physical_success": True}

        self.assertTrue(d.dispatch(1, run))
        with self.assertRaises(ValueError):
            d.dispatch(1, run)
        self.assertEqual(calls, ["pink"])

    def test_schema(self):
        self.assertEqual(
            SCHEMA, json.loads((ROOT / "configs/decision.schema.json").read_text())
        )
        for change in (dict(revision=True), dict(extra=True), dict(status="wait")):
            with self.assertRaises(ValueError):
                Dialogue().record("Blue", decision("blue") | change)


class PhysicsTests(unittest.TestCase):
    def test_window(self):
        rows = [
            dict(tick=t, object=dict(origin=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0]))
            for t in range(0, 121, 6)
        ]
        self.assertTrue(stable(rows, bool))
        self.assertFalse(stable(rows[1:], bool))
        self.assertFalse(stable(rows, lambda r: r["tick"] != 6))
        rows[1]["object"]["origin"][0] = 0.00501
        self.assertFalse(stable(rows, bool))
        rows[1]["object"]["origin"][0] = 0
        rows[1]["object"]["quaternion_wxyz"] = [math.cos(0.026), math.sin(0.026), 0, 0]
        self.assertFalse(stable(rows, bool))

    def test_tilt(self):
        a = math.radians(0.373) / 2
        self.assertAlmostEqual(tilt_deg([math.cos(a), math.sin(a), 0, 0]), 0.373)
        with self.assertRaises(ValueError):
            tilt_deg([0] * 4)

    def test_t3_requires_both_bodies_throughout_stability_window(self):
        runs = json.loads((ROOT / "benchmarks/trials.json").read_text("utf-8"))
        trace = next(run["stability"] for run in runs if run["id"] == "T3")
        verify_stability("T3", trace)
        for body in ("object", "banana"):
            for index in (0, 10, 20):
                with self.subTest(body=body, index=index):
                    mutated = [row.copy() for row in trace]
                    del mutated[index][body]
                    with self.assertRaisesRegex(ValueError, "missing pose"):
                        verify_stability("T3", mutated)

    def test_clearance_requires_recheck(self):
        nav = SimpleNamespace(
            build_map=lambda _: None,
            stop=lambda: None,
            plan=lambda _: None,
            follow=self.fail,
        )
        bridge = SimpleNamespace(world=SimpleNamespace(get_physics_dt=lambda: 1 / 60))
        result = execute(
            bridge,
            SimpleNamespace(sample=lambda: None),
            [("drive", ([1, 1], []))],
            lambda: nav,
            lambda: True,
        )
        self.assertEqual(result["reason"], "still blocked")

    def test_replan(self):
        try:
            from workstation_assistant.grid import Grid
        except ModuleNotFoundError as exc:
            if exc.name == "numpy":
                self.skipTest("Grid requires NumPy")
            raise
        grid = Grid([-1, 0], [([-0.25, -0.5], [0.25, 0.5])])
        route = grid.plan([1, 0])
        self.assertGreater(len(route), 2)
        self.assertTrue(all(grid.line_free(a, b) for a, b in zip(route, route[1:])))
        self.assertIsNone(Grid([-1, 0], [([-0.25, -3], [0.25, 3])]).plan([1, 0]))

    def test_grid_includes_workcell_edges(self):
        try:
            from workstation_assistant.grid import Grid
        except ModuleNotFoundError as exc:
            if exc.name == "numpy":
                self.skipTest("Grid requires NumPy")
            raise
        targets = ([3.8, 0], [0, 2.8], [0, 2.78], [3.8, 2.8],
                   [-3.8, 2.8], [3.8, -2.8], [-3.8, -2.8])
        for resolution in (0.05, 0.07):
            for target in targets:
                with self.subTest(target=target, resolution=resolution):
                    self.assertEqual(Grid([0, 0], []).plan(target, resolution)[-1], target)
                    self.assertEqual(Grid(target, []).plan([0, 0], resolution)[0], target)

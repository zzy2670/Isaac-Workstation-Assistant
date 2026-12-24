"""Check the public replay against the benchmark and the physical sample window."""
import csv
import sys
from decimal import Decimal
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from workstation_assistant.metrics import stable, tilt_deg

TABLE = [
    ("T1 L02", 131.735, 157.76, 1, 0.363),
    ("T2 L02", 99.359, 176.17, 1, None),
    ("T3", 198.157, 201.54, 2, None),
    ("T4 L01", 144.735, 144.23, 1, 0.360),
    ("T4 L02", 147.562, 157.76, 1, 0.363),
    ("T5 L03", 158.156, 143.88, 3, 0.373),
]


def require(condition, context):
    if not condition:
        raise ValueError(context)


def verify_stability(label, trace):
    require(len(trace) == 21, label + " observation count")
    bodies = ("object", "banana") if label == "T3" else ("object",)
    require(
        stable(
            trace,
            lambda s: abs(s["object"]["origin"][2] * 1000 - s["z_mm"]) < 0.001,
            required_bodies=bodies,
        ),
        label + " missing pose, invalid cadence or pose drift",
    )
    required = ["inside_original_D", "upright_within_10_degrees", "open", "supported", "withdrawn"]
    if label == "T3":
        required.append("banana_inside_supported")
    for sample in trace:
        require(all(sample[k] is True for k in required)
                and sample["holding"] is False, label + " release")


def verify():
    data = ROOT / "benchmarks"
    viewer = ROOT / "viewer"
    runs = json.loads((data / "trials.json").read_text("utf-8"))
    html = (viewer / "index.html").read_text("utf-8")
    embedded = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    require(json.loads(embedded) == runs, "Viewer data differs from JSON")
    with (data / "trials.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    require(len(rows) == len(runs) == len(TABLE), "Unexpected trial count")
    with (data / "motion.csv").open(newline="") as file:
        reader = csv.reader(file)
        next(reader)
        traces = {}
        previous = None
        for sample in reader:
            case = sample[0]
            if case != previous:
                require(case not in traces, "Noncontiguous motion trace")
                traces[case] = []
                previous = case
            traces[case].append(sample)
    require(list(traces) == [t[0] for t in TABLE], "Motion case order")
    for i, (row, run, expected) in enumerate(zip(rows, runs, TABLE)):
        label = expected[0]
        require(tuple(run[key] for key in row) == expected, label + " metrics")
        require(all((str(run[k]) if run[k] is not None else "") == v
                    for k, v in row.items()), label + " CSV mismatch")
        require(run["status"] == "passed" and len(run["response_s"]) == run["calls"],
                label + " outcome or call count")
        samples = traces[label]
        ticks = [Decimal(r[1]) for r in samples]
        require(ticks == list(range(7, 7 + len(samples))), label + " physics ticks")
        require(ticks[-1] >= run["stability"][-1]["tick"], label + " truncated trace")
        heights = [float(r[2]) for r in samples]
        require(round((max(heights) - heights[0]) * 1000, 2) == run["lift_mm"],
                label + " measured lift")
        if label == "T3":
            pick = [float(r[3]) for r in samples if r[3]]
            require(round((max(pick) - pick[0]) * 1000, 2) == 160.17, "Banana pickup")
        if run["cup_tilt_deg"] is not None:
            angles = [tilt_deg(tuple(map(float, r[4:]))) for r in samples if r[4]]
            require(round(max(angles), 3) == run["cup_tilt_deg"], label + " measured tilt")
        last = -1
        for phase in run["phases"]:
            require(last < phase["wall_s"] <= run["wall_s"], label + " clock")
            last = phase["wall_s"]
            for camera in ("front", "wrist"):
                frame = viewer / "frames" / f"{i}-{phase['phase']}-{camera}.jpg"
                require(frame.read_bytes().startswith(b"\xff\xd8"), str(frame))
        verify_stability(label, run["stability"])
    decisions = [[turn["decision"] for turn in r["turns"]] for r in runs]
    require(decisions[0][0]["status"] == "needs_clarification"
            and decisions[0][1]["target_color"] == decisions[0][2]["remembered_color"] == "blue"
            and not decisions[0][2]["should_execute"], "T1 memory")
    require([(d["target_color"], d["revision"]) for d in decisions[1][1:]]
            == [("yellow", 0), ("pink", 1)], "T2 correction")
    distractor = runs[1]["distractor_displacement_mm"]
    start, end = distractor["start_xyz_mm"], distractor["end_xyz_mm"]
    require(len(start) == len(end) == 3 and all(map(math.isfinite, start + end)),
            "T2 distractor coordinates")
    displacement = math.dist(start, end)
    require(displacement < 0.001 and math.isclose(displacement, distractor["distance_mm"],
                                                 rel_tol=0, abs_tol=1e-12),
            "T2 distractor displacement")
    require([d["action"] for d in decisions[-1][1:]] == ["wait", "resume"], "T5 recovery")
    require(sum(round(s * 1000) for r in runs for s in r["response_s"]) == 75780,
            "Response latency total")
    print("6 selected passes | 9 responses in 75.78 s | 6 stable release windows")


if __name__ == "__main__":
    verify()

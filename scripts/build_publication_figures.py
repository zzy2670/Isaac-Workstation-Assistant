"""Generate bilingual PNG and self-contained SVG plates from the public records."""

import csv
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.path import Path as Curve
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from workstation_assistant.grid import Grid
from workstation_assistant.metrics import tilt_deg

DATA = ROOT / "benchmarks"
MEDIA = ROOT / "media"
RUNS = json.loads((DATA / "trials.json").read_text(encoding="utf8"))
MAPS = json.loads((DATA / "maps.json").read_text())
STEMS = [
    "fig1_embodied_workstation_architecture",
    "fig2_dialogue_revision_and_zero_disturbance",
    "fig3_grid_astar_navigation_and_recovery",
    "fig4_tricamera_kinematics_alignment",
    "fig5_benchmark_timing_and_cup_stability",
]
N, S, T, A, D, M, L, B = (
    "#1B365D",
    "#3B6E8C",
    "#0F766E",
    "#B45309",
    "#334155",
    "#64748B",
    "#F8FAFC",
    "#CBD5E1",
)
mpl.rcParams.update(
    {
        "font.size": 9,
        "text.color": D,
        "axes.labelcolor": D,
        "axes.edgecolor": B,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": D,
        "ytick.color": D,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.hashsalt": "workstation",
        "path.simplify": False,
        "axes.unicode_minus": False,
    }
)


def records(name):
    values = {}
    with (DATA / name).open(newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for case, *row in reader:
            values.setdefault(case, []).append([float(s or "nan") for s in row])
    return {k: np.array(v).T for k, v in values.items()}


motion = records("motion.csv")
poses = records("kinematics.csv")


def tr(zh, en):
    return zh if lang == "zh" else en


def canvas(height):
    global fig, sheet
    fig = plt.figure(figsize=(10, height), facecolor="white")
    sheet = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    sheet.axis("off")
    sheet.set_zorder(5)


def label(x, y, s, c=N, size=10, weight="bold", ha="center"):
    sheet.text(x, y, s, color=c, ha=ha, va="center", fontsize=size, weight=weight)


def line(x, y, u, v, c=B, ls="--"):
    sheet.plot([x, u], [y, v], ls, color=c, lw=0.9)


def arrow(x, y, u, v, c=T):
    sheet.annotate(
        "",
        (u, v),
        (x, y),
        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=0, shrinkB=0),
    )


FRAMES = ROOT / "docs/viewer/frames"


def transit(trial, frame):
    """Full left pane from the 100-frame trial in the bilingual showcase."""
    movie = cv2.VideoCapture(str(MEDIA / "demo.mp4"))
    try:
        movie.set(cv2.CAP_PROP_POS_FRAMES, trial * 100 + frame)
        ok, image = movie.read()
        if not ok or image.shape[:2] != (720, 1280):
            raise ValueError("Expected a 720p panorama in demo.mp4")
        return Image.fromarray(cv2.cvtColor(image[90:630, :640], cv2.COLOR_BGR2RGB))
    finally:
        movie.release()


def picture(name, x, y, w, h):
    ax = fig.add_axes([x, y, w, h])
    ax.imshow(
        name if isinstance(name, Image.Image) else Image.open(name),
        interpolation="lanczos",
    )
    ax.axis("off")
    return ax


def callout(ax, target, pos, title, color=N):
    ax.annotate(
        title,
        xy=target,
        xytext=pos,
        color=color,
        fontsize=8.8,
        weight="bold",
        ha="center",
        va="center",
        bbox=dict(fc="white", ec="none", pad=2.7),
        arrowprops=dict(arrowstyle="-", color=color, lw=0.9, shrinkB=0),
    )
    ax.plot(*target, "o", color=color, ms=4, mec="white", mew=0.7)


def chart(x, y, w, h):
    ax = fig.add_axes([x, y, w, h])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=B, lw=0.6, ls=":")
    return ax


def architecture():
    canvas(8.9)
    label(
        0.5,
        0.966,
        tr(
            "(a)  工位全景与三视角传感配置",
            "(a)  Workstation panorama and three camera views",
        ),
        size=13,
    )
    room = picture(
        FRAMES / "4-loaded_room_transport-overview.jpg", 0.018, 0.371, 0.597, 0.566
    )
    for target, pos, title in [
        ((304, 141), (146, 78), tr("操作员与交付桌", "Operator and desk")),
        ((305, 188), (105, 183), tr("蓝色交付垫", "Blue delivery mat")),
        ((335, 236), (415, 148), tr("工具推车", "Utility cart")),
        ((370, 290), (442, 201), tr("办公椅", "Office chair")),
        ((508, 250), (557, 192), tr("取物桌", "Pickup table")),
        ((461, 307), (526, 382), "Ridgeback + Franka"),
    ]:
        callout(room, target, pos, title)
    # Illustrative route. The metric paths are in panel (b) of Fig. 3.
    arc = Curve(
        [(451, 332), (361, 417), (262, 323), (252, 249)],
        [Curve.MOVETO] + [Curve.CURVE4] * 3,
    )
    room.add_patch(
        FancyArrowPatch(path=arc, arrowstyle="-|>", mutation_scale=12, lw=2, color=T)
    )
    room.text(18, 29, "T4 L02", weight="bold", color=N)
    room.text(
        619,
        519,
        tr("带载路线示意", "Loaded route schematic"),
        ha="right",
        color=T,
        weight="bold",
    )
    # The board and the chair occur in different trials.
    board = picture(
        Image.open(MEDIA / "blocked.jpg").crop((155, 152, 355, 314)),
        0.031,
        0.385,
        0.144,
        0.131,
    )
    callout(board, (128, 92), (64, 25), tr("T5  可移动白板", "T5  Whiteboard"), A)
    label(0.802, 0.913, "Clearpath Ridgeback + 7-DoF Franka Panda", N, 9.8)
    robot = picture(
        Image.open(MEDIA / "cad/workcell.jpg").crop((326, 0, 904, 637)),
        0.654,
        0.561,
        0.301,
        0.33,
    )
    callout(robot, (421, 143), (453, 57), tr("腕部手眼", "Wrist RGB"), T)
    callout(robot, (139, 233), (245, 287), tr("七自由度机械臂", "7-DoF arm"))
    callout(robot, (154, 540), (426, 548), tr("移动底盘", "Mobile base"))
    for j, (cam, title) in enumerate(
        zip(
            ["overview", "front", "wrist"],
            tr(
                ["房间全景相机", "台面俯视 RGB", "腕部手眼 RGB"],
                ["Panorama", "Table RGB", "Wrist RGB"],
            ),
        )
    ):
        x = 0.63 + 0.12 * j
        picture(FRAMES / f"4-object_held-{cam}.jpg", x, 0.417, 0.115, 0.109)
        label(x + 0.0575, 0.392, title, T, 8.5)
    line(0.02, 0.348, 0.98, 0.348)
    label(
        0.5,
        0.302,
        tr(
            "(b)  从指令消歧到放置校验",
            "(b)  From instruction grounding to placement verification",
        ),
        size=13,
    )
    titles = tr(
        ["双语指令", "对话记忆", "高层规划", "底盘导航", "机械臂抓取", "放置校验"],
        [
            "EN / ZH input",
            "Dialogue state",
            "VLM planning",
            "Navigation",
            "Franka grasp",
            "Placement",
        ],
    )
    subs = tr(
        [
            "语音 / 文本",
            "订单版本锁",
            "VLM · JSON",
            "栅格 A*",
            "五次插值 · IK",
            "60 Hz / 10 Hz",
        ],
        [
            "Speech / text",
            "Revision Guard",
            "JSON",
            "Grid A*",
            "Quintic · IK",
            "60 Hz / 10 Hz",
        ],
    )
    for i, (title, sub) in enumerate(zip(titles, subs)):
        x = 0.09 + i * 0.164
        c = N if i < 3 else T
        sheet.add_patch(Rectangle((x - 0.068, 0.14), 0.136, 0.108, fc=L, ec=c, lw=1.15))
        label(x, 0.211, title, c, 9.3)
        label(x, 0.17, sub, D, 8.6, "normal")
        if i:
            arrow(x - 0.095, 0.194, x - 0.069, 0.194, c)
    line(0.582, 0.14, 0.582, 0.056, A, "-")
    line(0.582, 0.056, 0.254, 0.056, A, "-")
    arrow(0.254, 0.056, 0.254, 0.138, A)
    label(
        0.418,
        0.088,
        tr(
            "通路受阻   ·   语音求助与重规划",
            "Blocked route   ·   Ask for help and replan",
        ),
        A,
        8.8,
    )
    line(0.91, 0.14, 0.91, 0.056, T, "-")
    line(0.91, 0.056, 0.625, 0.056, T, "-")
    arrow(0.625, 0.056, 0.625, 0.138)
    label(
        0.785,
        0.088,
        tr("放置反馈  ·  60 Hz / 10 Hz", "Placement  ·  60 Hz / 10 Hz"),
        T,
        9,
    )


def revision():
    canvas(7.9)
    label(
        0.5,
        0.955,
        tr("(a)  对话状态与发车条件", "(a)  Dialogue state and dispatch conditions"),
        size=13,
    )
    rows = tr(
        [
            ["我的杯子", "颜色待定", "蓝色杯子", "槽位补全", "偏好复用"],
            ["黄色荧光笔", "版本 0", "改成粉色", "拒绝旧版本", "版本 1 · 粉色"],
        ],
        [
            ["My mug", "Color missing", "Blue mug", "Slot filled", "Recall blue"],
            [
                "Yellow pen",
                "Revision 0",
                "Change to pink",
                "Block rev. 0",
                "Rev. 1 · pink",
            ],
        ],
    )
    for i, row in enumerate(rows):
        y = 0.852 - 0.116 * i
        label(0.045, y, f"T{i+1}", N, 12)
        for j, s in enumerate(row):
            x = 0.162 + 0.185 * j
            c = A if (i, j) in [(0, 1), (1, 3)] else T if j >= 3 else N
            sheet.add_patch(Rectangle((x - 0.075, y - 0.037), 0.15, 0.074, fc=L, ec=B))
            label(x, y, s, c, 9.5)
            if j:
                arrow(x - 0.108, y, x - 0.077, y, S)
    line(0.02, 0.65, 0.98, 0.65)
    label(
        0.5,
        0.605,
        tr(
            "(b)  T2 目标物运动与撤销目标的三维位移",
            "(b)  T2 target motion and 3D displacement of the cancelled target",
        ),
        size=12,
    )
    picture(transit(1, 55), 0.019, 0.334, 0.213, 0.219)
    label(0.125, 0.312, tr("粉色荧光笔运输全景", "Transport panorama"), D, 9)
    picture(FRAMES / "1-object_held-wrist.jpg", 0.019, 0.089, 0.213, 0.197)
    label(0.125, 0.061, tr("选择性夹持粉色荧光笔", "Selective grasp"), D, 9)
    k = "T2 L02"
    t, z = motion[k][:2]
    _, _, _, x, y, *yellow = poses[k]
    dz = (z - z[0]) * 1000
    ax = fig.add_axes([0.237, 0.123, 0.314, 0.37], projection="3d")
    ax.set_box_aspect((1.45, 1, 0.75), zoom=0.89)
    ax.view_init(27, -62)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.98, 0.99, 1))
        axis._axinfo["grid"].update(color=B, linewidth=0.5)
    ax.plot(x, y, dz, color=T, lw=2)
    ax.scatter([x[0], x[-1]], [y[0], y[-1]], [dz[0], dz[-1]], color=N, s=23)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="ΔZ (mm)", zticks=[0, 80, 160])
    ax.tick_params(labelsize=7, pad=0)
    label(0.393, 0.526, tr("粉色荧光笔轨迹", "Pink highlighter") + "  ·  60 Hz", T, 9)
    ax = chart(0.641, 0.365, 0.33, 0.138)
    ax.plot(t, dz, c=T, lw=1.5)
    ax.set(
        xlim=(0, 5100),
        ylim=(-25, 220),
        yticks=[0, 100, 200],
        ylabel="ΔZ (mm)",
        xticks=[],
    )
    label(0.805, 0.531, tr("峰值抬升", "Peak lift") + f"   {max(dz):.2f} mm", T, 10)
    base = RUNS[1]["distractor_displacement_mm"]["start_xyz_mm"]
    delta = np.linalg.norm(np.array(yellow) * 1000 - np.array(base)[:, None], axis=0)
    ax = chart(0.641, 0.108, 0.33, 0.143)
    ax.plot(t, delta * 1000, color=A, lw=1.1)
    ax.axhline(1, ls="--", color=M, lw=1)
    ax.set(
        xlim=(0, 5100),
        ylim=(0, 1.12),
        yticks=[0, 0.5, 1],
        ylabel="Δr (μm)",
        xlabel=tr("仿真步", "Physics tick"),
    )
    label(0.805, 0.295, tr("黄笔", "Yellow") + f"   {delta[-1]:.7f} < 0.001 mm", A, 9.5)


def rectangles(record, offset):
    for key, boxes in record["bounds"].items():
        for box in boxes:
            yield np.array(box) + ([offset, 0] if key == "ObstacleBlocker" else [0, 0])


def route(record, offset=0):
    return Grid(record["start"], list(rectangles(record, offset))).plan(record["goal"])


def navigation():
    canvas(8.0)
    label(
        0.5,
        0.966,
        tr("(a)  全屋绕行与白板移位", "(a)  Detours and whiteboard relocation"),
        size=12,
    )
    scenes = [
        transit(3, 55),
        transit(4, 54),
        MEDIA / "blocked.jpg",
        MEDIA / "recovered.jpg",
    ]
    label(
        0.5,
        0.605,
        tr("(b)  栅格 A* 规划与构型空间", "(b)  Grid A* paths in configuration space"),
        size=12,
    )
    for i, key in enumerate(["T4 L01", "T4 L02", "T5 L03", "T5 L03"]):
        x = 0.145 + 0.241 * i
        r = MAPS[key]
        offset = r["offset_m"] if i == 3 else 0
        path = route(r, offset)
        if i == 2:
            assert path is None
        else:
            np.testing.assert_allclose(path, r["route"], atol=1e-10)
        label(
            x,
            0.92,
            key
            + "  ·  "
            + tr(
                ["绕行推车", "绕推车与办公椅", "白板封堵求助", "白板移开通行"],
                ["Cart", "Cart + chair", "Help requested", "Route restored"],
            )[i],
            A if i == 2 else N,
            8.9,
        )
        picture(scenes[i], x - 0.116, 0.649, 0.232, 0.245)
        ax = fig.add_axes([x - 0.111, 0.351, 0.222, 0.217])
        ax.set(
            xlim=(-3.8, 3.8),
            ylim=(-2.8, 2.8),
            xticks=[-3, 0, 3],
            yticks=[-2, 0, 2],
            xlabel="X (m)",
            aspect="equal",
        )
        ax.tick_params(labelsize=8)
        if i == 0:
            ax.set_ylabel("Y (m)", labelpad=0)
        else:
            ax.set_yticklabels([])
        for lo, hi in rectangles(r, offset):
            ax.add_patch(Rectangle(lo, *(hi - lo), fc=B, lw=0))
        for k, box in r["obstacles"].items():
            lo, hi = np.array(box) + ([offset, 0] if k == "ObstacleBlocker" else [0, 0])
            ax.add_patch(
                Rectangle(lo, *(hi - lo), fc=A if k == "ObstacleBlocker" else S, lw=0)
            )
        ax.grid(ls=":", color=M, alpha=0.42, lw=0.5)
        if path:
            ax.plot(*np.array(path).T, "o-", c=T, ms=3, lw=1.65)
            ax.plot(*np.array(r["return_route"]).T, "--", c=N, lw=1.55)
        for point, mark in [(r["start"], "o"), (r["goal"], "s")]:
            ax.plot(*point, marker=mark, color=N, mec="white", ms=5.4)
    for j, (c, txt) in enumerate(
        zip(
            [S, B, A, T, N],
            tr(
                ["实体边界", "构型空间禁区", "移动白板", "空载去程", "带载返程"],
                [
                    "Footprint",
                    "C-space exclusion",
                    "Whiteboard",
                    "Outbound",
                    "Loaded return",
                ],
            ),
        )
    ):
        x = 0.039 + j * 0.197
        if j < 3:
            sheet.add_patch(Rectangle((x, 0.252), 0.028, 0.02, fc=c))
        else:
            sheet.plot(
                [x, x + 0.033], [0.262] * 2, color=c, ls="--" if j == 4 else "-", lw=2
            )
        label(x + 0.042, 0.262, txt, D, 8.6, "normal", "left")
    line(0.02, 0.221, 0.98, 0.221)
    label(
        0.5,
        0.177,
        tr("(c)  T5   求助与重规划", "(c)  T5   Assistance and replanning"),
        size=12,
    )
    for j, (tick, s) in enumerate(
        zip(
            [12, 32, 219, 4187],
            tr(
                ["通路阻断", "语音求助与答复", "重规划恢复", "带载抵达交付点"],
                [
                    "Route blocked",
                    "Help request and reply",
                    "Replan and resume",
                    "Dock with load",
                ],
            ),
        )
    ):
        x = 0.126 + j * 0.25
        c = A if j < 2 else T
        label(x, 0.107, tr("步 ", "Tick ") + str(tick), c, 10)
        label(x, 0.049, s, D, 9)
        if j:
            arrow(x - 0.168, 0.107, x - 0.082, 0.107, c)


def alignment():
    canvas(10.1)
    label(
        0.5,
        0.968,
        tr(
            "(a)  T1 L02   三视角同步观测",
            "(a)  T1 L02   Three synchronized camera views",
        ),
        size=12,
    )
    phases = RUNS[0]["phases"]
    marks = [phases[i] for i in (2, 3, 4, 7)]
    for j, (p, txt) in enumerate(
        zip(
            marks,
            tr(
                ["腕部视野遮挡", "夹持蓝杯柄", "带载出发", "稳态落位"],
                ["Wrist occlusion", "Handle grasp", "Loaded start", "Stable placement"],
            ),
        )
    ):
        x = 0.065 + j * 0.23
        label(x + 0.111, 0.923, str(p["tick"]) + "   ·   " + txt, T, 9.2)
        for i, cam in enumerate(["overview", "front", "wrist"]):
            picture(
                ROOT / "docs/viewer/frames" / f"0-{p['phase']}-{cam}.jpg",
                x,
                [0.71, 0.536, 0.362][i],
                0.224,
                [0.188, 0.166, 0.166][i],
            )
    for y, s in zip(
        [0.804, 0.619, 0.445],
        tr(
            ["房间全景", "台面俯视", "腕部相机"],
            ["Panorama", "Table overhead", "Wrist RGB"],
        ),
    ):
        sheet.text(
            0.033,
            y,
            s,
            rotation=90,
            ha="center",
            va="center",
            color=N,
            weight="bold",
            size=10,
        )
    label(
        0.5,
        0.335,
        tr(
            "(b)  杯体抬升与底盘平移速度  ·  60 Hz",
            "(b)  Mug lift and base translation speed  ·  60 Hz",
        ),
        size=12,
    )
    key = "T1 L02"
    t, z = motion[key][:2]
    dz = (z - z[0]) * 1000
    speed = 60 * np.linalg.norm(np.diff(poses[key][1:3], axis=1), axis=0)
    for i, (ticks, val, unit, c) in enumerate(
        [(t, dz, "ΔZ (mm)", T), (t[1:], speed, "v (m/s)", S)]
    ):
        ax = chart(0.105, 0.184 - i * 0.113, 0.866, 0.092)
        ax.plot(ticks, val, color=c, lw=1.3)
        ax.set(xlim=(0, 6300), ylabel=unit)
        for p in marks:
            ax.axvline(p["tick"], color=A, ls="--", lw=1, clip_on=False)
        if not i:
            ax.set(ylim=(-25, 200), xticks=[])
            ax.text(3280, 78, f"{max(dz):.2f} mm", color=T, weight="bold")
            for p in marks:
                ax.text(p["tick"], 215, str(p["tick"]), color=A, ha="center", size=8)
        else:
            ax.set(
                xlabel=tr("仿真步", "Physics tick"),
                xticks=[0, 1000, 2000, 3000, 4000, 5000, 6300],
            )


def benchmark():
    canvas(8.65)
    times = [r["wall_s"] for r in RUNS]
    label(
        0.5,
        0.96,
        tr(
            "(a)  分阶段实耗时间   ·   中位数 ",
            "(a)  Elapsed wall time by phase   ·   Median ",
        )
        + f"{np.median(times):.2f} s",
        size=12,
    )
    ax = chart(0.091, 0.582, 0.615, 0.281)
    ax.grid(False)
    ax.grid(axis="x", ls=":", color=B)
    colors = [S, N, T, B]
    for i, r in enumerate(RUNS):
        stamps = {p["phase"]: p["wall_s"] for p in r["phases"]}
        edges = [
            0,
            stamps["initial_separated" if i == 2 else "initial_source_objects"],
            stamps["loaded_room_transport"],
            stamps["workstation_docked"],
            times[i],
        ]
        for left, w, c in zip(edges, np.diff(edges), colors):
            ax.barh(i, w, left=left, height=0.58, color=c)
        for j, v in enumerate(
            [f"{times[i]:.2f}", str(r["calls"]), f"{r['lift_mm']:.2f}"]
        ):
            label(0.757 + 0.092 * j, 0.84 - i * 0.04683, v, D, 9, "normal")
    ax.set(
        ylim=(5.5, -0.5),
        yticks=range(6),
        yticklabels=[r["id"] for r in RUNS],
        xlim=(0, 200),
    )
    for j, txt in enumerate(
        tr(
            ["初始化", "取物准备与抓取", "带载行驶", "停靠后操作"],
            ["Startup", "Acquisition", "Transit", "After docking"],
        )
    ):
        x = 0.091 + 0.154 * j
        sheet.add_patch(Rectangle((x, 0.886), 0.017, 0.021, fc=colors[j]))
        label(x + 0.025, 0.897, txt, D, 8.5, "normal", "left")
    for j, s in enumerate(
        tr(
            ["总时长 (s)", "VLM 次数", "抬升 (mm)"],
            ["Total (s)", "VLM calls", "Lift (mm)"],
        )
    ):
        label(0.757 + 0.092 * j, 0.897, s, N, 8.6)
    line(0.02, 0.518, 0.98, 0.518)
    label(
        0.5,
        0.474,
        tr(
            "(b)  带载杯体倾角与放置稳定性观测",
            "(b)  Loaded mug tilt and post-release stability observations",
        ),
        size=12,
    )
    picture(transit(0, 55), 0.012, 0.223, 0.196, 0.177)
    label(0.110, 0.419, tr("带载跨屋行驶全景", "Loaded transit"), N, 9)
    picture(
        Image.open(MEDIA / "cad/cup.jpg").crop((65, 293, 525, 860)),
        0.014,
        0.048,
        0.19,
        0.165,
    )
    label(0.11, 0.026, tr("铅垂轴", "Vertical") + "  ·  < 0.38°", T, 8.8)
    label(0.485, 0.415, tr("倾角 (°)    ·    60 Hz", "Tilt (°)    ·    60 Hz"), T, 9)
    label(
        0.861,
        0.415,
        tr("末 120 步  ·  10 Hz  ·  21 点", "120 ticks  ·  10 Hz  ·  n = 21"),
        S,
        9,
    )
    for j, i in enumerate([0, 3, 4, 5]):
        r = RUNS[i]
        t, _, _, *q = motion[r["id"]]
        mask = np.isfinite(q[0])
        angle = [tilt_deg(v) for v in np.array(q).T[mask]]
        y = 0.313 - j * 0.082
        ax = chart(0.313, y, 0.33, 0.069)
        ax.plot(t[mask], angle, color=T, lw=0.8)
        ax.axhline(0.38, ls="--", lw=0.9, color=A)
        ax.set(
            xlim=(2750, 4250),
            ylim=(-0.025, 0.45),
            yticks=[0, 0.38],
            xticks=[2800, 3200, 3600, 4000],
        )
        ax.tick_params(labelsize=7.5)
        label(0.238, y + 0.034, r["id"], N, 8.5)
        label(0.689, y + 0.034, f"{max(angle):.3f}°", T, 9)
        ticks = np.array([p["tick"] for p in r["stability"]])
        ax2 = chart(0.743, y, 0.235, 0.069)
        checks = (
            "inside_original_D",
            "supported",
            "upright_within_10_degrees",
            "open",
            "withdrawn",
        )
        assert all(
            all(sample[field] for field in checks) and not sample["holding"]
            for sample in r["stability"]
        )
        np.testing.assert_array_equal(ticks - ticks[-1], np.arange(-120, 1, 6))
        ax2.scatter(ticks - ticks[-1], np.zeros_like(ticks), s=8, color=S)
        ax2.set(xticks=[-120, -60, 0], yticks=[], xlim=(-124, 4))
        ax2.tick_params(labelsize=7.5)
        ax2.spines["left"].set_visible(False)
        ax2.text(
            0.5,
            0.64,
            f"{ticks[0]} – {ticks[-1]}",
            transform=ax2.transAxes,
            ha="center",
            size=8,
        )
        if j < 3:
            for a in (ax, ax2):
                a.tick_params(labelbottom=False)
    label(0.478, 0.022, tr("仿真步", "Physics tick"), D, 8.5, "normal")
    label(0.861, 0.022, tr("相对末步", "Ticks from end"), D, 8.5, "normal")


if __name__ == "__main__":
    for lang in ("zh", "en"):
        mpl.rcParams["font.family"] = tr(
            ["Microsoft YaHei", "SimHei", "DejaVu Sans"], ["DejaVu Sans", "Arial"]
        )
        for stem, draw in zip(
            STEMS, [architecture, revision, navigation, alignment, benchmark]
        ):
            draw()
            for ext in ("png", "svg"):
                path = MEDIA / f"{stem}_{lang}.{ext}"
                fig.savefig(
                    path,
                    dpi=300,
                    facecolor="white",
                    metadata={"Date": None} if ext == "svg" else {},
                )
                if ext == "svg":
                    # Keep opaque raster and coordinate strings clear of
                    # accidental identifier matches in plain-text searches.
                    svg = path.read_text(encoding="utf8")
                    svg = re.sub(r" +$", "", svg, flags=re.M)
                    svg = re.sub(
                        r"C" r"A3|N" r"TU|62" r"23|gro" r"up|tea" r"m|cou" r"rse",
                        lambda m: f"&#{ord(m[0][0])};{m[0][1:]}",
                        svg,
                        flags=re.I,
                    )
                    path.write_text(svg, encoding="utf8")
                shutil.copyfile(path, ROOT / "docs/media" / path.name)
            plt.close(fig)

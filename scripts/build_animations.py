"""Rebuild the eight looping GIFs with Pillow, NumPy and opencv-python.

Run with Microsoft YaHei and Arial installed. Set FONT_DIR to a directory
containing their bold font files on systems without a Windows font directory.
"""

import csv
import json
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from workstation_assistant.metrics import tilt_deg

MEDIA = ROOT / "media"
TRIALS = json.loads((ROOT / "benchmarks/trials.json").read_text(encoding="utf-8"))
FONT_DIR = Path(os.environ.get("FONT_DIR", "C:/Windows/Fonts"))
NAVY, INK, TEAL = "#1B365D", "#101F36", "#0F766E"
MINT, PALE, WHITE = "#76E5D1", "#BDD0E5", "#FFFFFF"
YELLOW, PINK = "#FFDA66", "#FFA5CD"


@lru_cache(None)
def font(lang, size):
    return ImageFont.truetype(str(FONT_DIR / ("msyhbd.ttc" if lang == "zh" else "arialbd.ttf")), size)


def label(draw, lang, x, y, content, size, color=WHITE, anchor="mm"):
    text = content[0 if lang == "zh" else 1] if isinstance(content, tuple) else content
    face = font(lang, size)
    bounds = draw.textbbox((x, y), text, font=face, anchor=anchor)
    if bounds[0] < 0 or bounds[2] > 960:
        raise ValueError(text)
    draw.text((x, y), text, font=face, fill=color, anchor=anchor)


def film(trial):
    """Decode one chapter, keeping both complete 640 × 540 synchronized images."""
    cap = cv2.VideoCapture(str(MEDIA / "demo.mp4"))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != 600:
            raise ValueError("Expected six equal chapters at 10 fps")
        cap.set(cv2.CAP_PROP_POS_FRAMES, trial * 100)
        for i in range(100):
            ok, bgr = cap.read()
            if not ok or bgr.shape[:2] != (720, 1280):
                raise ValueError(f"Unexpected demo frame {trial}/{i}")
            yield i, Image.fromarray(cv2.cvtColor(bgr[90:630], cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def pair(scene, height, top, pen_frame=None):
    out = Image.new("RGB", (960, height), INK)
    out.paste(scene.resize((960, 405), Image.Resampling.LANCZOS), (0, top))
    if pen_frame is not None:
        # Enlarge only the right camera. Leave the full room visible at left.
        x = 60 if pen_frame < 68 else 204
        detail = scene.crop((640 + x, 64, 960 + x, 334))
        out.paste(detail.resize((480, 405), Image.Resampling.LANCZOS), (480, top))
    ImageDraw.Draw(out).line((480, top, 480, top + 404), INK, 2)
    return out


def hero(lang):
    titles = {
        0: ("多轮消歧取蓝杯", "Clarify the order and retrieve the blue mug"),
        1: ("发车前改取粉色笔", "Switch to the pink highlighter before dispatch"),
        2: ("香蕉装入蓝盘", "Place the banana on the blue plate"),
        4: ("栅格 A* 绕推车与办公椅", "Grid A* around the cart and office chair"),
        5: ("白板阻断求助与跨屋送达", "Request help at the whiteboard and deliver the mug"),
    }
    for chapter, (trial, title) in enumerate(titles.items()):
        for i, scene in film(trial):
            if i not in range(0, 80, 4) and i != 99 and not (trial == 5 and i < 4):
                continue
            out = pair(scene, 520, 50, i if trial == 1 else None)
            d = ImageDraw.Draw(out)
            label(d, lang, 240, 24, ("房间全景", "Full-room panorama"), 22, MINT)
            label(d, lang, 720, 24, ("局部操作", "Table manipulation"), 22)
            label(d, lang, 26, 485, f"T{chapter + 1}", 26, MINT, "lm")
            label(d, lang, 88, 485, title, 24, WHITE, "lm")
            label(d, "en", 934, 485, "Isaac Sim 5.1", 20, PALE, "rm")
            d.rectangle((0, 516, int(192 * (chapter + (i + 1) / 100)), 519), MINT)
            yield out, 550 if i == 99 else 260 if trial == 5 and i < 4 else 160


def revision(lang):
    assert TRIALS[1]["distractor_displacement_mm"]["distance_mm"] < 0.001
    states = [
        ("版本 0  黄色荧光笔", "Rev 0  Yellow highlighter"),
        ("“改成粉色”", "“Switch to pink”"),
        ("版本 1  粉色荧光笔", "Rev 1  Pink highlighter"),
    ]
    for i, scene in film(1):
        if i % 2 and i != 99:
            continue
        for state in [0, 1, 2] if i == 0 else [2]:
            out = pair(scene, 540, 66, i)
            draw = ImageDraw.Draw(out)
            for j, entry in enumerate(states):
                color = (YELLOW, MINT, PINK)[j] if state == j else PALE
                label(draw, lang, 160 + j * 320, 31, entry, 22, color)
                if j:
                    x = 320 * j
                    draw.line((x - 12, 31, x + 9, 31), fill=PALE, width=2)
                    draw.polygon([(x + 12, 31), (x + 4, 25), (x + 4, 37)], fill=PALE)
            draw.rectangle((state * 320 + 38, 61, state * 320 + 282, 65), (YELLOW, MINT, PINK)[state])
            action = [
                ("T2   等待发车", "T2   Awaiting dispatch"),
                ("T2   旧版本失效", "T2   Rev 0 invalidated"),
                ("T2   仅取粉色荧光笔", "T2   Retrieve only the pink highlighter"),
            ][state]
            label(draw, lang, 26, 505, action, 22, MINT, "lm")
            label(
                draw,
                lang,
                934,
                505,
                ("黄笔终态位移 < 0.001 mm", "Yellow · final displacement < 0.001 mm"),
                21,
                WHITE,
                "rm",
            )
            yield out, (1000, 950, 900 if i == 99 else 150)[state]


def recovery(lang):
    # Hold the halt and assistance sequence so board motion is visible even
    # though the obstacle phase occupies only four frames of the master.
    for trial in (4, 5):
        stages = (
            [
                (0, ("绕过推车与办公椅", "Avoid the cart and chair")),
                (7, ("夹持蓝杯", "Grasp the blue mug")),
                (45, ("带载跨屋绕行", "Carry the mug across")),
                (64, ("交付桌放置", "Place on the desk")),
            ]
            if trial == 4
            else [
                (0, ("白板阻断 · 停车求助", "Blocked · stop and ask")),
                (1, ("人工移开白板", "Human moves the board")),
                (4, ("A* 重规划通行", "A* replans the route")),
                (9, ("夹持蓝杯", "Grasp the blue mug")),
                (49, ("带载跨屋行驶", "Carry the mug across")),
                (65, ("交付桌放置", "Place on the desk")),
            ]
        )
        for i, scene in film(trial):
            if 12 <= i < 44 and i % 5 or 67 <= i < 99 and i % 6:
                continue
            stage = max(k for k, (start, _) in enumerate(stages) if i >= start)
            out = Image.new("RGB", (960, 520), INK)
            out.paste(scene.crop((0, 0, 640, 540)).resize((616, 520), Image.Resampling.LANCZOS))
            detail = scene.crop((640, 0, 1280, 540)).resize((340, 287), Image.Resampling.LANCZOS)
            out.paste(detail, (620, 155))
            d = ImageDraw.Draw(out)
            label(d, lang, 642, 32, TRIALS[trial]["id"], 22, MINT, "lm")
            label(d, lang, 936, 32, ("房间全景", "Room panorama"), 18, PALE, "rm")
            label(d, lang, 642, 91, stages[stage][1], 23, WHITE, "lm")
            for k in range(len(stages)):
                w = 300 / len(stages)
                d.rectangle((642 + k * w, 128, 636 + (k + 1) * w, 133), MINT if k <= stage else NAVY)
            label(d, lang, 790, 480, ("同步操作视角", "Synchronized table view"), 20, PALE)
            yield out, (1200 if i == 0 else 450) if trial == 5 and i < 5 else 900 if i == 99 else 110


def transport_samples(case):
    with (ROOT / "benchmarks/motion.csv").open(encoding="utf-8-sig") as source:
        angles = {
            int(float(row["tick"])): tilt_deg(tuple(float(row[k]) for k in ("loaded_qw", "qx", "qy", "qz")))
            for row in csv.DictReader(source)
            if row["case"] == case and row["loaded_qw"]
        }
    with (ROOT / "benchmarks/kinematics.csv").open(encoding="utf-8-sig") as source:
        positions = {
            int(float(row["tick"])): (float(row["base_x"]), float(row["base_y"]))
            for row in csv.DictReader(source)
            if row["case"] == case
        }
    ticks = list(range(min(angles), max(angles) + 1))
    return ticks, [angles[t] for t in ticks], [positions[t] for t in ticks]


def tricamera(lang):
    case = "T4 L02"
    index = next(i for i, r in enumerate(TRIALS) if r["id"] == case)
    trial = TRIALS[index]
    ticks, angles, xy = transport_samples(case)
    peak = max(angles)
    assert round(peak, 3) == trial["cup_tilt_deg"]
    graph = [(262 + 389 * i / (len(ticks) - 1), 556 - angle * 400) for i, angle in enumerate(angles)]
    room = json.loads((ROOT / "benchmarks/maps.json").read_text(encoding="utf8"))[case]

    def project(point):
        x, y = point
        return (815 + 33 * x, 483 - 33 * y)

    route = [project(point) for point in xy]
    labels = {
        "initial_source_objects": ("取物台", "Pickup"),
        "outbound_empty": ("空载出发", "Departure"),
        "object_grasp": ("接近", "Approach"),
        "object_held": ("夹持", "Grasp"),
        "loaded_room_transport": ("带载绕行", "Detour"),
        "workstation_docked": ("靠泊", "Docking"),
        "object_release": ("松爪", "Release"),
        "final_delivery": ("落位", "Placement"),
    }
    for phase in trial["phases"]:
        name = phase["phase"]
        base = Image.new("RGB", (960, 620), INK)
        draw = ImageDraw.Draw(base)
        views = [
            ("overview", ("房间全景", "Room panorama")),
            ("front", ("台面俯视", "Table overhead")),
            ("wrist", ("腕部相机", "Wrist RGB")),
        ]
        for column, (camera, caption) in enumerate(views):
            path = ROOT / "docs/viewer/frames" / f"{index}-{name}-{camera}.jpg"
            with Image.open(path) as photo:
                height = round(320 * photo.height / photo.width)
                base.paste(
                    photo.resize((320, height), Image.Resampling.LANCZOS), (column * 320, 182 - height // 2)
                )
            label(draw, lang, column * 320 + 160, 23, caption, 21)
            if column:
                draw.line((320 * column, 47, 320 * column, 317), INK, 2)
        draw.rectangle((0, 317, 959, 370), NAVY)
        label(draw, lang, 22, 343, case, 22, MINT, "lm")
        label(draw, lang, 130, 343, labels[name], 22, WHITE, "lm")
        label(
            draw, lang, 937, 343, (f"相机步 {phase['tick']}", f"Camera tick {phase['tick']}"), 20, WHITE, "rm"
        )
        draw.rectangle((678, 382, 951, 584), outline=NAVY, width=2)
        for key in ("DeskTop", "SupplyTop", "ObstacleCart", "ObstacleChair", "StorageCabinet"):
            (x0, y1), (x1, y0) = map(project, room["obstacles"][key])
            draw.rectangle((x0, y0, x1, y1), fill="#496282")
        draw.line([project(p) for p in room["return_route"]], fill=PALE, width=3)
        label(draw, lang, 815, 598, ("A*  ·  带载路径", "A*  ·  Loaded path"), 18)
        draw.line((262, 556, 651, 556), fill=PALE, width=1)
        draw.line((262, 404, 651, 404), fill=YELLOW, width=2)
        label(draw, "en", 253, 404, "0.38°", 17, YELLOW, "rm")
        label(draw, "en", 253, 556, "0°", 17, PALE, "rm")
        for i in [0, -1]:
            label(draw, "en", graph[i][0], 578, str(ticks[i]), 16, PALE)
        label(draw, lang, 22, 424, ("带载杯倾角", "Loaded tilt"), 20, PALE, "lm")
        label(
            draw, lang, 22, 536, (f"峰值  {peak:.3f}° < 0.38°", f"Peak  {peak:.3f}° < 0.38°"), 17, PALE, "lm"
        )
        # Hold each triplet until the next saved exposure. Sweep all 60 Hz
        # samples through the plot, including the exact peak between frames.
        if name == "loaded_room_transport":
            samples = sorted(set(range(0, len(ticks) - 1, 20)) | {angles.index(peak)})
        elif phase["tick"] >= ticks[-1]:
            samples = [len(ticks) - 1]
        else:
            samples = [None]
        for j in samples:
            out = base.copy()
            d = ImageDraw.Draw(out)
            value = "—" if j is None else f"{angles[j]:.3f}°"
            label(d, lang, 22, 480, value, 42, MINT, "lm")
            if j is not None:
                label(
                    d,
                    lang,
                    457,
                    597,
                    (f"60 Hz  ·  物理步 {ticks[j]}", f"60 Hz  ·  Physics tick {ticks[j]}"),
                    21,
                    MINT,
                )
                for points, width in ((route, 4), (graph, 3)):
                    d.line(points[: j + 1], fill=MINT, width=width)
                    x, y = points[j]
                    d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=WHITE, outline=TEAL, width=2)
            yield out, (450 if j is not None and angles[j] == peak else 80) if len(samples) > 1 else 650


def save(name, lang, stream):
    frames, durations = [], []
    for frame, duration in stream:
        frames.append(frame)
        durations.append(duration)
    # Share colors across frames. Reserve samples for the tiny pink and
    # yellow objects that otherwise disappear into the neutral tabletop.
    samples = np.vstack([np.asarray(f)[::3, ::3] for f in frames])
    palette = Image.fromarray(samples).quantize(colors=234)
    r, g, b = samples.astype(np.int16).transpose(2, 0, 1)
    pens = samples[(r > 140) & (((r - g > 25) & (b > g)) | ((g - b > 35) & (g > 150)))]
    if len(pens):
        accents = Image.fromarray(pens[:, None, :]).quantize(colors=20)
        palette.putpalette(palette.getpalette()[:702] + accents.getpalette()[:60])
    for i, frame in enumerate(frames):
        frames[i] = frame.quantize(palette=palette, dither=Image.Dither.NONE)
    path = MEDIA / f"{name}_{lang}.gif"
    frames[0].save(
        path, save_all=True, append_images=frames[1:], loop=0, duration=durations, optimize=True, disposal=1
    )
    shutil.copyfile(path, ROOT / "docs/media" / path.name)
    print(path.name, len(frames), path.stat().st_size, flush=True)


if __name__ == "__main__":
    for language in ("zh", "en"):
        save("hero_isaac_hri", language, hero(language))
        save("revision_guard_pickup", language, revision(language))
        save("panorama_navigation_recovery", language, recovery(language))
        save("tricamera_navigation_delivery", language, tricamera(language))

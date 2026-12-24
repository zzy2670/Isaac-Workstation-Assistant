"""Rebuild the bilingual five-task matrix from the public three-camera replay."""

from pathlib import Path
import shutil

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
# Each optional viewport is (left, top, width) in source pixels. Room views
# retain their entire 640 x 540 field. Every panel keeps the camera aspect.
ROWS = [
    (("蓝杯消歧与送达", "Blue mug selection and delivery"),
     ("蓝杯抬升 157.76 mm", "Mug lift  157.76 mm"), [
        ("0-initial_source_objects-overview", "双桌布局", "Room layout"),
        ("0-initial_source_objects-front", "白杯与蓝杯", "White and blue mugs", (221, 76, 278)),
        ("0-object_held-front", "提起蓝杯", "Blue mug lifted", (201, 0, 302)),
        ("0-final_delivery-front", "夹爪撤离", "Gripper withdrawn", (202, 37, 328)),
    ]),
    (("改单后抓取粉色荧光笔", "Revised order for the pink highlighter"),
     ("粉色笔抬升 176.17 mm", "Highlighter lift  176.17 mm"), [
        ("1-object_grasp-overview", "取物桌前停靠", "Docked at pickup"),
        ("1-object_grasp-front", "两支荧光笔", "Both highlighters", (99, 33, 275)),
        ("1-object_held-wrist", "夹持粉色笔", "Pink highlighter held"),
        ("1-final_delivery-wrist", "粉色笔落位", "Highlighter delivered"),
    ]),
    (("香蕉装入蓝盘后整盘送达", "Banana placement and plate delivery"),
     ("香蕉抬升 160.17 mm    带载蓝盘抬升 201.54 mm", "Banana lift  160.17 mm    Loaded plate lift  201.54 mm"), [
        ("2-loaded_ready-overview", "取物桌前起运", "Ready for transport"),
        ("2-banana_place-wrist", "夹持香蕉", "Banana held"),
        ("2-assembly_verified-wrist", "核验盘内位置", "Placement check"),
        ("2-final_delivery-front", "整盘交付", "Loaded plate delivered", (179, 66, 325)),
    ]),
    (("绕行推车与办公椅", "Navigation around the cart and chair"),
     ("两种布局均运送蓝杯", "Blue mug in both layouts"), [
        ("3-loaded_room_transport-overview", "L01  推车", "L01  Cart"),
        ("4-loaded_room_transport-overview", "L02  推车与办公椅", "L02  Cart and chair"),
        ("4-loaded_room_transport-wrist", "带杯返程", "Mug in transit"),
        ("4-final_delivery-front", "蓝杯落位", "Mug delivered", (202, 37, 328)),
    ]),
    (("白板阻断与协同清障", "Whiteboard obstruction and assisted clearance"),
     ("第 219 步恢复规划", "Route found at tick 219"), [
        ("5-blocked_human_assistance-overview", "白板封路", "Blocked aisle"),
        ("5-outbound_empty-overview", "白板移至侧面", "Whiteboard moved aside"),
        ("5-loaded_room_transport-wrist", "清障后带杯返程", "Return after clearance"),
        ("5-final_delivery-front", "交付后撤爪", "Gripper withdrawn", (202, 37, 328)),
    ]),
]


def draw(lang):
    k = int(lang == "en")
    mpl.rcParams.update({
        "font.family": "DejaVu Sans" if k else "Microsoft YaHei",
        "svg.hashsalt": "workstation",
        "svg.fonttype": "path",
    })
    width, height = 2680, 3600
    fig = plt.figure(figsize=(width / 300, height / 300), dpi=300, facecolor="white")
    navy, teal = "#1B365D", "#0F766E"

    def label(x, y, text, size, color, align="left", weight="bold"):
        return fig.text(x / width, 1 - y / height, text, size=size, color=color,
                        ha=align, va="center", weight=weight)

    for index, (title, metric, panels) in enumerate(ROWS):
        top = 54 + 714 * index
        label(36, top, f"T{index+1}", 13, teal)
        left = label(136, top, title[k], 11, navy)
        right = label(width - 36, top, metric[k], 9, teal, "right", "normal")
        assert left.get_window_extent().x1 + 40 < right.get_window_extent().x0
        for col, (name, zh, en, *view) in enumerate(panels):
            x = 36 + 656 * col
            frame = plt.imread(ROOT / "viewer/frames" / (name + ".jpg"))
            h, w = frame.shape[:2]
            u, v, span = view[0] if view else ((w - h * 640 / 540) / 2, 0, h * 640 / 540)
            ax = fig.add_axes([x / width, 1 - (top + 588) / height, 640 / width, 540 / height])
            ax.imshow(frame, extent=(0, w, h, 0), interpolation="bilinear")
            ax.set(xlim=(u, u + span), ylim=(v + span * 540 / 640, v))
            ax.axis("off")
            caption = label(x + 320, top + 628, (zh, en)[k], 9.2, navy, "center", "normal")
            assert caption.get_window_extent().width < 640

    for ext in ("png", "svg"):
        path = ROOT / "media" / f"fig6_five_scenarios_panoramic_matrix_{lang}.{ext}"
        fig.savefig(path, dpi=300, facecolor="white", metadata={"Date": None} if ext == "svg" else {})
        if ext == "svg":
            lines = path.read_text("utf8").splitlines()
            path.write_text("".join(line.rstrip() + "\n" for line in lines), "utf8")
        shutil.copyfile(path, ROOT / "docs/media" / path.name)
    plt.close(fig)


if __name__ == "__main__":
    for language in ("zh", "en"):
        draw(language)

"""Offline release checks. Run with Python 3 and Git from any directory."""

import hashlib
from html import unescape
from PIL import Image
import json
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import unittest
import sys
import os
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://zzy2670.github.io/Isaac-Workstation-Assistant/"
PUBLIC_MAIL = "127746031+zzy2670@users.noreply.github.com"

# Split literals so the policy can scan its own source without exceptions.
RESTRICTED = re.compile(
    r"Admi" r"nistrator|q7" r"n4-runtime|C" r"A3|"
    r"\bN" r"TU\b|Nan" r"yang|南" r"洋|M" r"Sc\b|硕" r"士|MA" r"62|62" r"23|"
    r"\bC" r"A[123]\b|Tab" r"le\s+III\b|表\s*I" r"II\b|cou" r"rse|assig" r"nment|"
    r"home" r"work|课" r"程|作" r"业|报" r"告|答" r"辩|gro" r"up|tea" r"m|collab" r"orator|"
    r"\b(ou" r"r|w" r"e)\s|小" r"组|团" r"队|队" r"友|分" r"工|我" r"们",
    re.I,
)
PRIVATE = re.compile(
    r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:[a-z]:[\\/]users|/home|/Users)[\\/][^/\s\\]+|"
    r"(?<![\d.])(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)|(?<!\.)\b\d{17}[\dx]\b|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b(?:gh[pousr]_|github_pat_|sk-)[\w-]{20,}|(?:api_key|password|token)\s*=\s*['\"][^'\"]{8,}",
    re.I,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def scan(text, location):
    for pattern, issue in ((RESTRICTED, "restricted text"), (PRIVATE, "possible private data")):
        match = pattern.search(text.replace(PUBLIC_MAIL, ""))
        if match:
            line = text.count("\n", 0, match.start()) + 1
            raise ValueError(f"{location}:{line}: {issue}")
    # PhysX uses this word for contact events.
    prose = re.sub(r"contact[ _]+rep" r"ort\b", "", text, flags=re.I)
    require(not re.search(r"\brep" r"orts?\b", prose, re.I), f"{location}: restricted wording")


def audit(files):
    seen = set()

    def inspect(name, data):
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            return
        seen.add(digest)
        if name.endswith(".svg"):
            data = unescape(data.decode("utf8")).encode("utf8")
            # Embedded raster payloads and path coordinates are not prose.
            data = re.sub(rb'data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+', b'', data)
            data = re.sub(rb' d="[Mm0-9., eE+LQCAZz\s-]+"', b'', data)
        if b"\0" in data:
            # Check readable metadata, leaving image content to visual inspection.
            data = b"\n".join(re.findall(rb"[\x20-\x7e]{12,}", data))
        scan(data.decode("utf-8"), name)

    for name in sorted(files):
        scan(name, "tracked path")
        inspect(name, (ROOT / name).read_bytes())

    # Include staged content and every distinct blob reachable from any ref.
    objects = {}
    for revision in ["", *git("rev-list", "--all").decode().splitlines()]:
        if revision:
            scan(git("show", "-s", "--format=%an <%ae>%n%cn <%ce>%n%B", revision).decode(), revision)
            tree = git("ls-tree", "-rz", revision)
        else:
            tree = git("ls-files", "-sz")
        for row in tree.decode().split("\0")[:-1]:
            info, name = row.split("\t", 1)
            scan(name, "Git path")
            oid = info.split()[2 if revision else 1]
            objects[oid] = name
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for oid, name in objects.items():
            proc.stdin.write((oid + "\n").encode())
            proc.stdin.flush()
            size = int(proc.stdout.readline().split()[2])
            inspect(f"{oid[:8]}:{name}", proc.stdout.read(size))
            require(proc.stdout.read(1) == b"\n", "Invalid Git object stream")
    require(proc.returncode == 0, "Git object check failed")
    print(f"Scanned {len(files)} tracked paths and {len(objects)} staged or historical blobs")


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.links = []
        self.videos = []
        self.images = []
        self.language = None
        self.ids = set()
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "html":
            self.language = dict(attrs).get("lang")
        if tag == "video":
            self.videos.append(dict(attrs))
        if tag == "img" and dict(attrs).get("src"):
            self.images.append(dict(attrs)["src"])
        for key, value in attrs:
            if key == "id":
                self.ids.add(value)
            elif key in ("href", "src", "poster", "data-src"):
                self.links.append(value)
            elif key == "srcset":
                self.links.extend(item.split()[0] for item in value.split(","))


def check_links(files):
    pages = {}
    for name in files:
        if not name.endswith((".md", ".html", ".css")):
            continue
        text = (ROOT / name).read_text("utf-8")
        page = pages[name] = Page(text)
        if name.endswith(".md"):
            page.links.extend(re.findall(r"\]\(\s*<?([^>\s)]+)", text))
            page.links.extend(re.findall(r"^\s*\[[^\]]+\]:\s*<?([^>\s]+)", text, re.M))
            for title in re.findall(r"^#+\s+(.+)$", text, re.M):
                page.ids.add(re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-"))
        page.links.extend(re.findall(r"""url\(\s*['"]?([^)'"\s]+)""", text))
    for name, page in pages.items():
        for link in page.links:
            error = f"{name}: invalid link {link}"
            require(link and not re.search(r"\s", link), error)
            url = urlsplit(link)
            if link.startswith(SITE):
                path = ROOT / "docs" / unquote(url.path[len(urlsplit(SITE).path):])
            elif url.scheme or url.netloc:
                require(url.scheme in ("http", "https") and url.hostname and not url.username, error)
                continue
            else:
                path = ROOT / name
                if url.path:
                    path = path.parent / unquote(url.path)
            if path.is_dir():
                path /= "index.html"
            target = path.resolve().relative_to(ROOT).as_posix()
            require(target in files, error)
            if name.startswith("docs/") or link.startswith(SITE):
                require(target.startswith("docs/"), error)
            if url.fragment and target in pages:
                require(unquote(url.fragment) in pages[target].ids, error)
    print("Checked local targets, Pages routes and external URL syntax")


def check_video(data, name):
    # Parse top-level boxes. An avc1 brand alone does not identify the video codec.
    boxes = {}
    pos = 0
    while pos < len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind = data[pos + 4:pos + 8]
        if size == 1:
            size = int.from_bytes(data[pos + 8:pos + 16], "big")
        require(8 <= size <= len(data) - pos, f"{name}: invalid MP4 box")
        boxes.setdefault(kind, data[pos + 8:pos + size])
        pos += size
    require(b"moov" in boxes and boxes.get(b"mdat") and
            list(boxes).index(b"moov") < list(boxes).index(b"mdat"), f"{name}: faststart missing")
    movie = boxes[b"moov"]
    require(re.search(rb"stsd.{12}avc[13]", movie, re.S) and b"avcC" in movie, f"{name}: H.264 missing")
    sample = re.search(rb"stsd.{12}avc[13].{24}(.{4})", movie, re.S)
    require(sample and int.from_bytes(sample[1][:2], "big") == 1280 and
            int.from_bytes(sample[1][2:], "big") == 720, f"{name}: expected 1280 x 720")
    count = re.search(rb"stsz.{8}(.{4})", movie, re.S)
    require(count and int.from_bytes(count[1], "big") == 600, f"{name}: expected 600 frames")
    require(b"mvhd" in movie, name)
    header = movie.split(b"mvhd", 1)[1]
    offset, width = (20, 8) if header[0] == 1 else (12, 4)
    scale = int.from_bytes(header[offset:offset + 4], "big")
    duration = int.from_bytes(header[offset + 4:offset + 4 + width], "big")
    require(scale and duration == 60 * scale, f"{name}: expected a 60 s reel")


def check_assets(files):
    runs = json.loads((ROOT / "benchmarks/trials.json").read_text("utf-8"))
    frames = {f"{i}-{p['phase']}-{camera}.jpg" for i, run in enumerate(runs)
              for p in run["phases"] for camera in ("overview", "front", "wrist")}
    require(len(frames) == 153, "Expected 51 synchronized camera triples")
    for prefix in ("viewer/", "docs/viewer/"):
        html = (ROOT / prefix / "index.html").read_text("utf-8")
        data = html.split('id="data">', 1)[1].split("</script>", 1)[0]
        require(json.dumps(json.loads(data), sort_keys=True) == json.dumps(runs, sort_keys=True),
                f"{prefix}: embedded JSON differs")
        folder = prefix + "frames/"
        require({folder + f for f in frames} == {s for s in files if s.startswith(folder)},
                f"{folder}: unexpected frame inventory")
    for name in files:
        path = ROOT / name
        if name.startswith(("media/", "viewer/")) or name.startswith("benchmarks/") and path.suffix in (".csv", ".json"):
            require("docs/" + name in files and path.read_bytes() == (ROOT / "docs" / name).read_bytes(),
                    f"{name}: Pages copy differs or missing")
        if path.suffix == ".mp4":
            check_video(path.read_bytes(), name)
        elif path.suffix == ".gif":
            data = path.read_bytes()
            require(data.startswith((b"GIF89a", b"GIF87a")) and len(data) < 25_000_000, name)
            with Image.open(path) as gif:
                require(gif.info.get("loop") == 0 and gif.n_frames >= 10, name)
                height = 620 if "tricamera_" in name else 540 if "revision_" in name else 520
                require(gif.size == (960, height), name)
        elif path.suffix == ".svg":
            svg = ET.parse(path)
            require(svg.getroot().tag.endswith("}svg") and len(svg.findall(".//{*}path")) > 10, name)
        elif path.suffix == ".png":
            require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), name)
            with Image.open(path) as fig:
                require(fig.width >= 2400 and all(abs(x-300)<.1 for x in fig.info.get("dpi",(0,0)))
                        and fig.getpixel((0,0))[:3] == (255,255,255), name)
        elif path.suffix == ".jpg":
            data = path.read_bytes()
            require(data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"), name)
            if name.endswith("-overview.jpg") or path.name in ("blocked.jpg", "recovered.jpg"):
                with Image.open(path) as photo:
                    require(photo.size == (640, 540) and photo.mode == "RGB" and not photo.getexif()
                            and not {"comment", "icc_profile", "xmp"}.intersection(photo.info), name)
                    photo.load()
    require((ROOT/"media/demo.mp4").read_bytes() != (ROOT/"media/demo_en.mp4").read_bytes(),
            "Missing localized video")
    print("Checked trial JSON, 153 frames per viewer, media formats and Pages copies")


def check_records():
    hashes = {
        "motion.csv": "771769e675b06b2899f44d71055a5da6972c52c713356f326c5f23ad11c41990",
        "trials.csv": "dda256a63244fb259609a844764533805c9eaf5d308e26d2fcd226404cb6f6b9",
        "trials.json": "0cd11dd458158e27d9b71f9b7e6a39969ee92c6f3c001080c9c5e5e9a30c37a0",
        "kinematics.csv": "50fffb36a1c5db4e694f75eeec8c3b2e12c3606bf830b69c4214c3c6b96bd294",
        "maps.json": "9bbd15bb3042f63032ecbdb1192d27290e38ff5f1ca62dde4a3510fb37a4e671",
    }
    for name, expected in hashes.items():
        data = (ROOT / "benchmarks" / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == expected, name)
    frames = hashlib.sha256()
    for frame in sorted((ROOT / "viewer/frames").glob("*.jpg")):
        frames.update(frame.read_bytes())
    require(frames.hexdigest() == "853579656b1c49beb58c90d0029faf153d2c548cfd1f917b3ee130e7b2769713",
            "Camera records changed")


def check_runtime(files):
    require(not any("__pycache__" in Path(f).parts or f.lower().endswith(".pyc")
                    for f in files), "Tracked Python bytecode")
    require(not any(f.startswith("scenes/official_assets/") for f in files), "Local robot assets")
    rooms = ("L01_cart", "L02_chair", "L03_blocked", "L04_plated")
    stages = ("L01_with_cameras", "scene_with_cameras", "L03_with_cameras", "L04_with_cameras")
    robot = "./official_assets/Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd"
    for stem in rooms + stages:
        name = f"scenes/{stem}.usda"
        require(name in files, name)
        scene = (ROOT / name).read_text("utf8")
        require(scene.startswith("#usda 1.0") and all(token in scene for token in
                ('def PhysicsScene', 'metersPerUnit = 1', 'upAxis = "Z"', '"MugBlue"',
                 '"PenPink"', '"Banana"', '"PlateBlue"')), name)
        require(re.findall(r"@([^@]+)@", scene) == ([robot] if stem in stages else []), name)
        if stem in stages:
            require('def Camera "Overview"' in scene and '"OfficialRobot"' in scene, name)
    for module in ("scene_runtime", "episode_runner", "dynamic_obstacles",
                   "manipulation_contacts", "speed_sweep", "navigation"):
        name = f"src/workstation_assistant/{module}.py"
        require(name in files, name)
        compile((ROOT / name).read_bytes(), name, "exec")


def check_presentation(files):
    figures = ["fig1_embodied_workstation_architecture", "fig2_dialogue_revision_and_zero_disturbance",
               "fig3_grid_astar_navigation_and_recovery", "fig4_tricamera_kinematics_alignment",
               "fig5_benchmark_timing_and_cup_stability", "fig6_five_scenarios_panoramic_matrix"]
    loops = ["hero_isaac_hri", "revision_guard_pickup", "panorama_navigation_recovery", "tricamera_navigation_delivery"]
    media = {"media/demo.mp4", "media/demo_en.mp4", "media/blocked.jpg", "media/recovered.jpg",
             "media/cad/workcell.jpg", "media/cad/cup.jpg", "media/cad/pick.jpg"}
    for lang, locale, readme, home in [("zh","zh-CN","README.md","docs/index.html"),
                                       ("en","en","README.en.md","docs/en.html")]:
        images = {f"media/{s}_{lang}.png" for s in figures} | {f"media/{s}_{lang}.gif" for s in loops}
        vectors = {f"media/{s}_{lang}.svg" for s in figures}
        media.update(images | vectors)
        for name in (readme,home):
            text = (ROOT/name).read_text("utf8")
            page = Page(text)
            if lang == "zh":
                require(len(re.findall(r"[\u4e00-\u9fff]", text[:1000])) >= 40, name)
            require(not re.search(r"<small>\s*0\d\s*/|用户说[‘“]把我的杯子|从[‘“]我的杯子[’”]到", text),
                    f"{name}: obsolete introduction")
            require(all(s in text for s in ("60 Hz", "153", "176.17", "160.17", "201.54",
                    "0.0003424", "146.1485", "75.780", "219", "223", "236", "--dry-run")), name)
            expected = "media/demo.mp4" if lang == "zh" else "media/demo_en.mp4"
            if name == home:
                require(set(page.images) == images and text.index("<video") < text.index("<h2")
                        and any(x.startswith("viewer/index.html") for x in page.links), name)
                require({x for x in page.links if x.endswith(".mp4")} == {expected}, name)
                require(page.language == locale and page.videos and "app.js" in page.links, name)
                require([v.get("src") for v in page.videos] == [expected], name)
                for attrs in page.videos:
                    require({"controls","muted","playsinline","loop","autoplay"} <= attrs.keys()
                            and attrs.get("preload") == "auto", name)
                refs = set(page.links)
            else:
                require(280 <= len(text.splitlines()) <= 380, f"{name}: introduction length")
                require(set(re.findall(r"!\[[^\]]*\]\((media/[^)]+)\)", text)) == images,
                        f"{name}: missing inline image")
                refs = set(re.findall(r"\]\((media/[^)]+)\)", text))
                require({x for x in refs if x.endswith(".mp4")} == {expected}, name)
                require(("README.en.md" if lang=="zh" else "README.md") in text, name)
            require({x for x in refs if x.endswith((".png",".gif",".svg"))} == images | vectors,
                    f"{name}: localized media")
    for prefix in ("","docs/"):
        require({f for f in files if f.startswith(prefix+"media/")} == {prefix+m for m in media},
                prefix+"media inventory")
    js = (ROOT/"docs/app.js").read_text("utf8")
    viewer = (ROOT/"docs/viewer/index.html").read_text("utf8")
    require(all(t in js for t in ("DOMContentLoaded","IntersectionObserver","v.muted = true","v.play().catch")),
            "Video autoplay")
    require(Page(viewer).language == "zh-CN" and all(t in viewer for t in
            ("overview", "front", "wrist", "playing = true","% frames.length", "range.oninput", "暂停", "自动播放", "setPlaying(false)")),
            "Camera playback")
    for text in (viewer,js,(ROOT/"docs/index.html").read_text("utf8")):
        require("navigator.language" not in text, "Unexpected locale selection")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner().run(suite)
    require(result.wasSuccessful() and result.testsRun >= 26 and not result.skipped, "Incomplete offline tests")
    subprocess.run([sys.executable, "scripts/verify_hri_trials.py"], cwd=ROOT, check=True)
    tracked = set(git("ls-files", "-z").decode().split("\0")[:-1])
    required = {"README.md", "README.en.md", "LICENSE", "docs/.nojekyll", "docs/index.html",
                "docs/en.html", "docs/app.js", "docs/style.css", "media/demo.mp4",
                "viewer/index.html", "tests/test_state_machine_and_metrics.py", "scripts/verify_repo.py",
                "scripts/build_animations.py", "scripts/build_publication_figures.py",
                "scripts/build_scenario_matrix.py", "scenes/README.md", "scripts/run_episode.py",
                "tests/test_episode.py", "tests/test_physics.py", ".gitignore"}
    require(required <= tracked, f"Missing tracked files: {sorted(required - tracked)}")
    require("README.zh-CN.md" not in tracked, "Unexpected alternate README")
    check_runtime(tracked)
    check_records()
    check_presentation(tracked)
    check_assets(tracked)
    check_links(tracked)
    audit(tracked)
    identity = f"zzy2670 <{PUBLIC_MAIL}>"
    require(git("branch", "--show-current").strip() == b"main" and
            git("rev-list","--count","HEAD").strip() == b"1", "Expected a single root on main")
    require(git("log","-1","--format=%an <%ae>%n%cn <%ce>").decode().splitlines() ==
            [identity,identity], "Release identity mismatch")
    print("Release checks passed")

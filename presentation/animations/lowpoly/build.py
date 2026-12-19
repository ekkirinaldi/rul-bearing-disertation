#!/usr/bin/env python3
"""Render the 16:9 low-poly sidang scenes with the HyperFrames render kit (ANIM_KIT).

    python3 build.py <scene>|all [--snap 1.0,4.5] [--draft]

A scene is scenes/<scene>.html. Its length comes from <meta name="duration">.
Output: ../out/lowpoly/<scene>.mp4 (1920x1080, 30 fps) and <scene>.sheet.jpg.
--snap writes PNG frames at the given seconds instead of a video (fast check).
"""
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = Path(os.environ.get("ANIM_KIT", Path.home() / "claude-animation-skills" / "kit"))
sys.path.insert(0, str(KIT))
import anim  # noqa: E402

OUT = HERE.parent / "out" / "lowpoly"
WORK = HERE / ".work"


def duration_of(html):
    m = re.search(r'<meta name="duration" content="([\d.]+)"', html)
    if not m:
        sys.exit("scene has no <meta name=\"duration\">")
    return float(m.group(1))


def prepare(scene):
    src = HERE / "scenes" / f"{scene}.html"
    html = src.read_text(encoding="utf-8")
    dur = duration_of(html)
    work = WORK / scene
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "index.html").write_text(html.replace("__DURATION__", f"{dur:.3f}"), encoding="utf-8")
    for f in (KIT / "fonts").glob("*.woff2"):
        anim.link(f, work / "fonts" / f.name)
    anim.link(KIT / "vendor" / "gsap.min.js", work / "vendor" / "gsap.min.js")
    t = KIT / "node_modules" / "three"
    anim.link(t / "build" / "three.module.js", work / "vendor" / "three" / "three.module.js")
    shutil.copytree(HERE / "lib", work / "lib")
    return work, dur


def sheet(video, out, n=6):
    rate = n / anim.duration(video)
    anim.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf",
              f"fps={rate:.5f},scale=480:270,tile=3x2", "-frames:v", "1", out])


def build(scene, snap=None):
    anim.check_setup(True)
    work, dur = prepare(scene)
    OUT.mkdir(parents=True, exist_ok=True)
    if snap:
        snaps = OUT / f"{scene}.snaps"
        shutil.rmtree(snaps, ignore_errors=True)
        anim.snapshots(work, snap, snaps)
        return
    out = OUT / f"{scene}.mp4"
    anim.render(work, out)
    sheet(out, OUT / f"{scene}.sheet.jpg")
    print(f"done: {out} ({dur:.1f} s)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    snap = [float(x) for x in a[a.index("--snap") + 1].split(",")] if "--snap" in a else None
    scenes = sorted(p.stem for p in (HERE / "scenes").glob("*.html")) if a[0] == "all" else [a[0]]
    for s in scenes:
        build(s, snap)

#!/usr/bin/env python3
"""Render the minimal 2D sidang explainers (white, navy line art, 16:9).

    python3 build.py <scene>|all [--snap 1.0,4.5]

A scene is scenes/<scene>.html; its length comes from <meta name="duration">.
Output: ../out/minimal/<scene>.mp4 (1920x1080, 30 fps), <scene>.web.mp4 and
<scene>.sheet.jpg. --snap writes PNG frames at the given seconds instead.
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

OUT = HERE.parent / "out" / "minimal"
WORK = HERE / ".work"


def build(scene, snap=None):
    anim.check_setup(False)
    html = (HERE / "scenes" / f"{scene}.html").read_text(encoding="utf-8")
    m = re.search(r'<meta name="duration" content="([\d.]+)"', html)
    if not m:
        sys.exit("scene has no <meta name=\"duration\">")
    dur = float(m.group(1))
    work = WORK / scene
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    (work / "index.html").write_text(html.replace("__DURATION__", f"{dur:.3f}"), encoding="utf-8")
    for f in (KIT / "fonts").glob("*.woff2"):
        anim.link(f, work / "fonts" / f.name)
    anim.link(KIT / "vendor" / "gsap.min.js", work / "vendor" / "gsap.min.js")
    shutil.copytree(HERE / "lib", work / "lib")
    OUT.mkdir(parents=True, exist_ok=True)
    if snap:
        snaps = OUT / f"{scene}.snaps"
        shutil.rmtree(snaps, ignore_errors=True)
        anim.snapshots(work, snap, snaps)
        return
    out = OUT / f"{scene}.mp4"
    anim.render(work, out)
    anim.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-c:v", "libx264", "-crf", "20", "-preset", "slow",
              "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
              "-color_trc", "bt709", "-movflags", "+faststart", "-an", OUT / f"{scene}.web.mp4"])
    rate = 6 / anim.duration(out)
    anim.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-vf", f"fps={rate:.5f},scale=640:360,tile=3x2",
              "-frames:v", "1", OUT / f"{scene}.sheet.jpg"])
    print(f"done: {out} ({dur:.1f} s)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    snap = [float(x) for x in a[a.index("--snap") + 1].split(",")] if "--snap" in a else None
    scenes = sorted(p.stem for p in (HERE / "scenes").glob("*.html")) if a[0] == "all" else [a[0]]
    for s in scenes:
        build(s, snap)

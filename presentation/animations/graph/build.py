#!/usr/bin/env python3
"""Self-drawing line graphs for the sidang deck (16:9).

    python3 build.py <name>|all [--snap 2.5]

specs/<name>.json holds the series (made by make_specs.py from the replay
runs). Output: ../out/graph/<name>.mp4 (1920x1080, 30 fps) and <name>.sheet.jpg.
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = Path(os.environ.get("ANIM_KIT", Path.home() / "claude-animation-skills" / "kit"))
sys.path.insert(0, str(KIT))
import anim  # noqa: E402

OUT = HERE.parent / "out" / "graph"
WORK = HERE / ".work"


def build(name, snap=None):
    anim.check_setup(False)
    spec = json.loads((HERE / "specs" / f"{name}.json").read_text())
    dur = 0.4 + spec.get("draw", 4.2) + 1.2 + spec.get("hold", 2.0)
    work = WORK / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    html = (HERE / "template.html").read_text().replace("__SPEC__", json.dumps(spec)).replace("__DURATION__", f"{dur:.3f}")
    (work / "index.html").write_text(html)
    for f in (KIT / "fonts").glob("*.woff2"):
        anim.link(f, work / "fonts" / f.name)
    anim.link(KIT / "vendor" / "gsap.min.js", work / "vendor" / "gsap.min.js")
    OUT.mkdir(parents=True, exist_ok=True)
    if snap:
        anim.snapshots(work, snap, OUT / f"{name}.snaps")
        return
    out = OUT / f"{name}.mp4"
    anim.render(work, out)
    rate = 6 / anim.duration(out)
    anim.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-vf", f"fps={rate:.5f},scale=640:360,tile=3x2",
              "-frames:v", "1", OUT / f"{name}.sheet.jpg"])
    print(f"done: {out} ({dur:.1f} s)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    snap = [float(x) for x in a[a.index("--snap") + 1].split(",")] if "--snap" in a else None
    names = sorted(p.stem for p in (HERE / "specs").glob("*.json")) if a[0] == "all" else [a[0]]
    for n in names:
        build(n, snap)

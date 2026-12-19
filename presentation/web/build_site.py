#!/usr/bin/env python3
"""Build the web presentation for toto.vektor.international.

    python3 build_site.py [deck.pptx]

Reads the deck (default: the newest "Slide Pak Toto Sidang V*.pptx"), places
each finished low-poly animation after its slide (videos.json), and writes a
static site to ./site: index.html, media/, video/<scene>.mp4 and a poster frame.
Scenes that have not been rendered yet are skipped with a note.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTS = [ROOT / "presentation" / "animations" / "out" / d for d in ("minimal", "graph", "lowpoly")]


def locate(scene, ext):
    """The rendered clip, from the low-poly scenes or the line graphs."""
    return next((d / f"{scene}{ext}" for d in OUTS if (d / f"{scene}{ext}").exists()), OUTS[0] / f"{scene}{ext}")
SITE = HERE / "site"


def newest_deck():
    decks = [p for p in (ROOT / "manuscript" / "final-manuscript").glob("Slide Pak Toto Sidang V*.pptx")
             if "animasi" not in p.name]
    decks = [d for d in decks if re.search(r"V(\d+)\.pptx$", d.name)]
    return max(decks, key=lambda d: int(re.search(r"V(\d+)\.pptx$", d.name).group(1)))


def main():
    deck = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_deck()
    plan = json.loads((HERE / "videos.json").read_text())
    (SITE / "video").mkdir(parents=True, exist_ok=True)
    ready = []
    for v in plan:
        src = locate(v["scene"], ".web.mp4")
        if not src.exists():
            print(f"skip {v['scene']}: not rendered yet")
            continue
        dst = SITE / "video" / f"{v['scene']}.mp4"
        if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
            dst.write_bytes(src.read_bytes())
        poster = SITE / "video" / f"{v['scene']}.jpg"
        if not poster.exists() or poster.stat().st_mtime < src.stat().st_mtime:
            # a line graph's poster is its finished last frame
            seek = ["-sseof", "-0.1"] if src.parent.name in ("graph", "minimal") else ["-ss", "1.2"]
            subprocess.run(["ffmpeg", "-v", "error", "-y", *seek, "-i", str(src), "-frames:v", "1",
                            "-q:v", "4", str(poster)], check=True)
        ready.append({**v, "src": f"video/{v['scene']}.mp4", "poster": f"video/{v['scene']}.jpg"})
    tmp = HERE / ".videos.build.json"
    tmp.write_text(json.dumps(ready))
    subprocess.run([sys.executable, str(HERE / "tools" / "pptx2html.py"), str(deck), "--videos", str(tmp),
                    "--out", str(SITE)], check=True)
    tmp.unlink()
    print(f"deck: {deck.name}; animations placed: {len(ready)} of {len(plan)}")


if __name__ == "__main__":
    main()

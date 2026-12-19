#!/usr/bin/env python3
"""Insert the low-poly animations into the sidang deck as full-screen video slides.

    python3 presentation/tools/insert_animations.py <deck.pptx> <out.pptx> [--crf 26]

Placement comes from presentation/web/videos.json ("after" counts visible
slides, as in the web deck). Each animation gets its own slide right after the
figure it explains, with the video starting automatically when the slide
opens. The source deck is never modified.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parents[2]
OUTS = [ROOT / "presentation" / "animations" / "out" / d for d in ("minimal", "graph", "lowpoly")]
PLAN = ROOT / "presentation" / "web" / "videos.json"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"

TIMING = """<p:timing xmlns:p="{P}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>
<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>
<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>
<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>
<p:par><p:cTn id="5" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>
<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="6" dur="{DUR}" fill="hold"/><p:tgtEl><p:spTgt spid="{SPID}"/></p:tgtEl></p:cBhvr></p:cmd>
</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>
</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>
<p:video><p:cMediaNode vol="80000"><p:cTn id="7" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:endCondLst><p:cond evt="onStopAudio" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:endCondLst></p:cTn><p:tgtEl><p:spTgt spid="{SPID}"/></p:tgtEl></p:cMediaNode></p:video>
</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>"""


def duration_ms(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return int(float(r.stdout.strip()) * 1000)


def encode(src, dst, crf):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c:v", "libx264", "-crf", str(crf), "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
                    "-color_trc", "bt709", "-movflags", "+faststart", "-an", str(dst)], check=True)


def poster(src, dst, last=False):
    seek = ["-sseof", "-0.1"] if last else ["-ss", "1.2"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *seek, "-i", str(src), "-frames:v", "1", "-q:v", "3", str(dst)],
                   check=True)


def blank_layout(prs):
    return min(prs.slide_layouts, key=lambda l: len(l.placeholders))


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    src, out = Path(a[0]), Path(a[1])
    if src.resolve() == out.resolve():
        sys.exit("refusing to overwrite the source deck")
    crf = int(a[a.index("--crf") + 1]) if "--crf" in a else 26
    plan = json.loads(PLAN.read_text())
    prs = Presentation(str(src))
    sldIdLst = prs.slides._sldIdLst
    ids = list(sldIdLst)
    visible = [i for i, s in enumerate(prs.slides) if s._element.get("show") != "0"]
    tmp = Path(tempfile.mkdtemp())
    placed = []
    # insert from the last target backwards so earlier positions stay valid
    for v in sorted(enumerate(plan), key=lambda e: (e[1]["after"], e[0]), reverse=True):
        v = v[1]
        master = next((d / f"{v['scene']}.mp4" for d in OUTS if (d / f"{v['scene']}.mp4").exists()), None)
        if master is None:
            print(f"skip {v['scene']}: not rendered")
            continue
        clip, still = tmp / f"{v['scene']}.mp4", tmp / f"{v['scene']}.jpg"
        encode(master, clip, crf)
        poster(clip, still, last=master.parent.name in ("graph", "minimal"))
        slide = prs.slides.add_slide(blank_layout(prs))
        for ph in list(slide.placeholders):
            ph._element.getparent().remove(ph._element)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = RGBColor(0x1A, 0x1F, 0x2B)
        mov = slide.shapes.add_movie(str(clip), 0, 0, prs.slide_width, prs.slide_height,
                                     poster_frame_image=str(still), mime_type="video/mp4")
        mov.name = f"Animasi {v['scene']}"
        old = slide._element.find(f"{{{P}}}timing")
        if old is not None:
            slide._element.remove(old)
        t = etree.fromstring(TIMING.replace("{P}", P).replace("{SPID}", str(mov.shape_id))
                             .replace("{DUR}", str(duration_ms(clip))))
        ext = slide._element.find(f"{{{P}}}extLst")
        if ext is not None:
            ext.addprevious(t)
        else:
            slide._element.append(t)
        slide.notes_slide.notes_text_frame.text = (
            f"Animasi: {v['title']}. Video berjalan otomatis saat slide dibuka; klik untuk lanjut setelah selesai.")
        # move the new slide right after its figure slide
        new_id = sldIdLst[-1]
        sldIdLst.remove(new_id)
        target = ids[visible[v["after"] - 1]]
        target.addnext(new_id)
        placed.append((v["after"], v["scene"], clip.stat().st_size))
    prs.save(str(out))
    for after, scene, size in sorted(placed):
        print(f"after slide {after:>2}: {scene}  ({size / 1e6:.1f} MB)")
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB), {len(placed)} animation slides")


if __name__ == "__main__":
    main()
